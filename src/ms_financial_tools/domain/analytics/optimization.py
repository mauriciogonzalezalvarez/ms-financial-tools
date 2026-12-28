"""Advanced portfolio optimization engines: Risk Parity, HRP, and Black-Litterman.

References
----------
- Maillard, Roncalli & Teïletche (2010): *The Properties of Equally Weighted
  Risk Contribution Portfolios*.
- López de Prado (2016): *Building Diversified Portfolios that Outperform
  Out-of-Sample* (Hierarchical Risk Parity / HRP).
- He & Litterman (1999): *The Intuition Behind Black-Litterman Model Portfolios*.
- Idzorek (2005): *A Step-by-Step Guide to the Black-Litterman Model*.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

from ms_financial_tools.domain.analytics.statistics import cov_to_corr, repair_psd
from ms_financial_tools.exceptions import DomainValidationError, OptimizationError


@dataclass(frozen=True)
class OptimizationResult:
    """Common output contract across Risk Parity, HRP, and Black-Litterman."""

    method: str
    weights: dict[str, float]
    expected_return: float | None
    volatility: float
    sharpe_ratio: float | None
    risk_contributions: dict[str, float]
    metadata: dict[str, object]


@dataclass(frozen=True)
class BlackLittermanView:
    """An absolute or relative investor view for Black-Litterman.

    - Absolute view: ``assets={"AAPL": 1.0}, expected_return=0.12``
    - Relative view: ``assets={"META": 1.0, "AAPL": -1.0}, expected_return=0.05``
    """

    assets: dict[str, float]
    expected_return: float
    confidence: float | None = None


def _compute_risk_contributions(
    symbols: list[str],
    weights: np.ndarray,
    cov: np.ndarray,
) -> tuple[float, dict[str, float]]:
    w = np.asarray(weights, dtype=float)
    port_var = max(float(w @ cov @ w), 1e-18)
    port_vol = float(np.sqrt(port_var))
    marginal = cov @ w
    rc = (w * marginal) / port_var
    return port_vol, {sym: round(float(val), 8) for sym, val in zip(symbols, rc, strict=True)}


def optimize_risk_parity(
    *,
    symbols: list[str],
    cov: np.ndarray,
    mu: np.ndarray | None = None,
    risk_free_rate: float = 0.04,
    risk_budget: dict[str, float] | None = None,
) -> OptimizationResult:
    """Solve Equal Risk Contribution (or custom risk-budget) portfolio."""
    n_assets = len(symbols)
    if n_assets < 2:
        raise DomainValidationError("Risk parity requires at least 2 assets.")
    cov_arr = repair_psd(cov)

    if risk_budget is None:
        budgets = np.full(n_assets, 1.0 / n_assets)
    else:
        budgets = np.array([float(risk_budget.get(s, 0.0)) for s in symbols], dtype=float)
        if np.any(budgets <= 0):
            raise DomainValidationError("All risk_budget entries must be strictly positive.")
        budgets /= budgets.sum()

    def objective(w: np.ndarray) -> float:
        port_var = float(w @ cov_arr @ w)
        if port_var <= 1e-18:
            return 1e9
        marginal = cov_arr @ w
        rc_frac = (w * marginal) / port_var
        return float(np.sum((rc_frac - budgets) ** 2))

    w0 = np.full(n_assets, 1.0 / n_assets)
    bounds = [(1e-6, 1.0)] * n_assets
    result = minimize(
        objective,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    if not result.success:
        raise OptimizationError(f"Risk parity solver failed: {result.message}")

    w = np.asarray(result.x, dtype=float)
    w /= w.sum()
    vol, rc_map = _compute_risk_contributions(symbols, w, cov_arr)
    exp_ret = float(w @ np.asarray(mu, dtype=float)) if mu is not None else None
    sharpe = (exp_ret - risk_free_rate) / vol if (exp_ret is not None and vol > 1e-12) else None

    return OptimizationResult(
        method="risk_parity",
        weights={s: round(float(v), 8) for s, v in zip(symbols, w, strict=True)},
        expected_return=exp_ret,
        volatility=vol,
        sharpe_ratio=sharpe,
        risk_contributions=rc_map,
        metadata={"risk_budget": {s: float(b) for s, b in zip(symbols, budgets, strict=True)}},
    )


def _cluster_variance(cov: np.ndarray, indices: list[int]) -> float:
    sub_cov = cov[np.ix_(indices, indices)]
    diag = np.maximum(np.diag(sub_cov), 1e-12)
    ivp = 1.0 / diag
    ivp /= ivp.sum()
    return float(ivp @ sub_cov @ ivp)


def optimize_hrp(
    *,
    symbols: list[str],
    cov: np.ndarray,
    mu: np.ndarray | None = None,
    risk_free_rate: float = 0.04,
    linkage_method: str = "single",
) -> OptimizationResult:
    """Compute Hierarchical Risk Parity (López de Prado, 2016).

    Steps:
        1. Correlation distance: ``d_{i,j} = sqrt(0.5 * (1 - rho_{i,j}))``
        2. Agglomerative tree clustering & quasi-diagonalization of ``cov``
        3. Recursive bisection using inverse-variance cluster weights.
    """
    n_assets = len(symbols)
    if n_assets < 2:
        raise DomainValidationError("HRP requires at least 2 assets.")
    cov_arr = repair_psd(cov)
    corr = cov_to_corr(cov_arr)
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)

    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method=linkage_method)
    ordered_idx = [int(i) for i in leaves_list(link)]

    weights = np.ones(n_assets, dtype=float)
    clusters: list[list[int]] = [ordered_idx]

    while clusters:
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left = cluster[:mid]
            right = cluster[mid:]
            var_left = _cluster_variance(cov_arr, left)
            var_right = _cluster_variance(cov_arr, right)
            alpha = 1.0 - var_left / max(var_left + var_right, 1e-18)
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    weights /= weights.sum()
    vol, rc_map = _compute_risk_contributions(symbols, weights, cov_arr)
    exp_ret = float(weights @ np.asarray(mu, dtype=float)) if mu is not None else None
    sharpe = (exp_ret - risk_free_rate) / vol if (exp_ret is not None and vol > 1e-12) else None

    return OptimizationResult(
        method="hrp",
        weights={s: round(float(v), 8) for s, v in zip(symbols, weights, strict=True)},
        expected_return=exp_ret,
        volatility=vol,
        sharpe_ratio=sharpe,
        risk_contributions=rc_map,
        metadata={
            "linkage_method": linkage_method,
            "quasi_diagonal_order": [symbols[i] for i in ordered_idx],
        },
    )


def optimize_black_litterman(
    *,
    symbols: list[str],
    cov: np.ndarray,
    market_weights: np.ndarray,
    views: list[BlackLittermanView],
    tau: float = 0.05,
    risk_aversion: float = 2.5,
    risk_free_rate: float = 0.04,
    allow_short: bool = False,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> OptimizationResult:
    """Compute Black-Litterman posterior returns and Max-Sharpe weights.

    Supports both absolute and relative views. When a view supplies
    ``confidence`` in ``(0, 1)``, Idzorek's (2005) proportional uncertainty
    mapping is used to populate its diagonal entry in ``Omega``; otherwise
    He & Litterman's default ``diag(P (tau Sigma) P^T)`` is applied.
    """
    n_assets = len(symbols)
    if n_assets < 2:
        raise DomainValidationError("Black-Litterman requires at least 2 assets.")
    if tau <= 0 or risk_aversion <= 0:
        raise DomainValidationError("tau and risk_aversion must be strictly positive.")

    cov_arr = repair_psd(cov)
    w_mkt = np.asarray(market_weights, dtype=float)
    if w_mkt.shape != (n_assets,) or np.any(w_mkt < 0) or w_mkt.sum() <= 0:
        raise DomainValidationError("market_weights must be non-negative and match symbols.")
    w_mkt = w_mkt / w_mkt.sum()

    # Step 1: Implied equilibrium excess returns (reverse optimization).
    pi = risk_aversion * (cov_arr @ w_mkt)
    tau_sigma = tau * cov_arr

    sym_idx = {s.upper(): i for i, s in enumerate(symbols)}

    if not views:
        posterior_mu = pi + risk_free_rate
    else:
        p_rows: list[np.ndarray] = []
        q_vals: list[float] = []
        omega_diag: list[float] = []

        for view in views:
            row = np.zeros(n_assets, dtype=float)
            if not view.assets:
                raise DomainValidationError("Each Black-Litterman view must reference >= 1 asset.")
            for raw_sym, coef in view.assets.items():
                sym = raw_sym.strip().upper()
                if sym not in sym_idx:
                    raise DomainValidationError(f"View references unknown symbol '{sym}'.")
                row[sym_idx[sym]] += float(coef)
            if np.allclose(row, 0.0):
                raise DomainValidationError("Black-Litterman view pick vector cannot be all zeros.")

            prior_var = max(float(row @ tau_sigma @ row), 1e-12)
            if view.confidence is not None:
                if not (0.0 < view.confidence < 1.0):
                    raise DomainValidationError("View confidence must be strictly in (0, 1).")
                # Idzorek (2005): omega_k = ((1 - c) / c) * (p_k^T tau Sigma p_k)
                omega_k = ((1.0 - view.confidence) / view.confidence) * prior_var
            else:
                omega_k = prior_var

            p_rows.append(row)
            q_vals.append(float(view.expected_return) - risk_free_rate)
            omega_diag.append(omega_k)

        p_mat = np.vstack(p_rows)
        q_vec = np.asarray(q_vals, dtype=float)
        omega = np.diag(omega_diag)

        # Step 2: Posterior expected excess returns via matrix inversion identity.
        inv_tau_sigma = np.linalg.pinv(tau_sigma)
        inv_omega = np.linalg.pinv(omega)
        m_mat = inv_tau_sigma + p_mat.T @ inv_omega @ p_mat
        rhs = inv_tau_sigma @ pi + p_mat.T @ inv_omega @ q_vec
        posterior_excess = np.linalg.solve(m_mat, rhs)
        posterior_mu = posterior_excess + risk_free_rate

    # Step 3: Optimize portfolio weights on posterior expected returns.
    low = min_weight if allow_short else max(0.0, min_weight)
    bounds = [(low, max_weight)] * n_assets
    w0 = w_mkt.copy()

    def neg_sharpe(w: np.ndarray) -> float:
        ret = float(w @ posterior_mu)
        vol = float(np.sqrt(max(float(w @ cov_arr @ w), 1e-16)))
        return -(ret - risk_free_rate) / vol

    result = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise OptimizationError(f"Black-Litterman weight solver failed: {result.message}")

    w = np.asarray(result.x, dtype=float)
    vol, rc_map = _compute_risk_contributions(symbols, w, cov_arr)
    exp_ret = float(w @ posterior_mu)
    sharpe = (exp_ret - risk_free_rate) / vol if vol > 1e-12 else 0.0

    return OptimizationResult(
        method="black_litterman",
        weights={s: round(float(v), 8) for s, v in zip(symbols, w, strict=True)},
        expected_return=exp_ret,
        volatility=vol,
        sharpe_ratio=sharpe,
        risk_contributions=rc_map,
        metadata={
            "tau": tau,
            "risk_aversion": risk_aversion,
            "implied_equilibrium_returns": {
                s: round(float(v + risk_free_rate), 6) for s, v in zip(symbols, pi, strict=True)
            },
            "posterior_expected_returns": {
                s: round(float(v), 6) for s, v in zip(symbols, posterior_mu, strict=True)
            },
            "views_count": len(views),
        },
    )
