"""Markowitz Mean-Variance Efficient Frontier engine using SciPy SLSQP.

Mathematical formulation
------------------------
- Expected portfolio return:  R_p(w) = w^T mu
- Portfolio volatility:       sigma_p(w) = sqrt(w^T Sigma w)
- Sharpe ratio:               SR(w) = (R_p(w) - r_f) / sigma_p(w)
- Budget constraint:          sum(w_i) = 1
- Box constraints:            min_weight <= w_i <= max_weight
                              (with ``allow_short=True`` allowing negative weights).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ms_financial_tools.domain.analytics.statistics import repair_psd
from ms_financial_tools.exceptions import DomainValidationError, OptimizationError


@dataclass(frozen=True)
class PortfolioPoint:
    """A single portfolio along the efficient frontier."""

    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe_ratio: float


@dataclass(frozen=True)
class EfficientFrontierConfig:
    """Parameterized constraints and resolution for Markowitz optimization."""

    risk_free_rate: float = 0.04
    min_weight: float = 0.0
    max_weight: float = 1.0
    allow_short: bool = False
    n_points: int = 25


@dataclass(frozen=True)
class EfficientFrontierResult:
    """Key portfolios and sampled frontier points."""

    min_volatility: PortfolioPoint
    max_sharpe: PortfolioPoint
    frontier_points: list[PortfolioPoint]
    target_return_portfolio: PortfolioPoint | None = None
    target_risk_portfolio: PortfolioPoint | None = None


def _build_bounds(
    n_assets: int,
    config: EfficientFrontierConfig,
) -> list[tuple[float, float]]:
    low = config.min_weight
    if not config.allow_short and low < 0.0:
        low = 0.0
    high = config.max_weight
    if low > high:
        raise DomainValidationError(f"min_weight ({low}) cannot exceed max_weight ({high}).")
    if low * n_assets > 1.0 + 1e-9:
        raise DomainValidationError(
            f"Infeasible box constraints: min_weight ({low}) * {n_assets} > 1.0."
        )
    if high * n_assets < 1.0 - 1e-9:
        raise DomainValidationError(
            f"Infeasible box constraints: max_weight ({high}) * {n_assets} < 1.0."
        )
    return [(low, high)] * n_assets


def _to_point(
    symbols: list[str],
    weights: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float,
) -> PortfolioPoint:
    w = np.asarray(weights, dtype=float)
    ret = float(w @ mu)
    vol = float(np.sqrt(max(float(w @ cov @ w), 0.0)))
    sharpe = (ret - risk_free_rate) / vol if vol > 1e-12 else 0.0
    return PortfolioPoint(
        weights={sym: round(float(val), 8) for sym, val in zip(symbols, w, strict=True)},
        expected_return=ret,
        volatility=vol,
        sharpe_ratio=sharpe,
    )


def _solve_min_vol(
    cov: np.ndarray,
    bounds: list[tuple[float, float]],
    extra_constraints: list[dict] | None = None,
) -> np.ndarray:
    n_assets = cov.shape[0]
    w0 = np.full(n_assets, 1.0 / n_assets)
    constraints: list[dict] = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if extra_constraints:
        constraints.extend(extra_constraints)

    result = minimize(
        lambda w: float(w @ cov @ w),
        w0,
        jac=lambda w: 2.0 * (cov @ w),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise OptimizationError(f"Minimum volatility solver failed: {result.message}")
    return np.asarray(result.x, dtype=float)


def _solve_max_sharpe(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float,
    bounds: list[tuple[float, float]],
) -> np.ndarray:
    n_assets = len(mu)
    w0 = np.full(n_assets, 1.0 / n_assets)

    def neg_sharpe(w: np.ndarray) -> float:
        ret = float(w @ mu)
        vol = float(np.sqrt(max(float(w @ cov @ w), 1e-16)))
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
        raise OptimizationError(f"Max Sharpe solver failed: {result.message}")
    return np.asarray(result.x, dtype=float)


def _solve_max_return(
    mu: np.ndarray,
    bounds: list[tuple[float, float]],
    cov: np.ndarray | None = None,
    max_volatility: float | None = None,
) -> np.ndarray:
    n_assets = len(mu)
    w0 = np.full(n_assets, 1.0 / n_assets)
    constraints: list[dict] = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if cov is not None and max_volatility is not None:
        target_var = max_volatility**2
        constraints.append({"type": "ineq", "fun": lambda w: target_var - float(w @ cov @ w)})

    result = minimize(
        lambda w: -float(w @ mu),
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise OptimizationError(f"Target risk / max return solver failed: {result.message}")
    return np.asarray(result.x, dtype=float)


def compute_efficient_frontier(
    *,
    symbols: list[str],
    mu: np.ndarray,
    cov: np.ndarray,
    target_return: float | None = None,
    target_risk: float | None = None,
    config: EfficientFrontierConfig | None = None,
) -> EfficientFrontierResult:
    """Compute min-vol, max-sharpe, sampled efficient frontier, and optional targets."""
    cfg = config or EfficientFrontierConfig()
    n_assets = len(symbols)
    if n_assets < 2:
        raise DomainValidationError("Efficient frontier requires at least 2 assets.")

    mu_arr = np.asarray(mu, dtype=float)
    cov_arr = repair_psd(cov)
    if mu_arr.shape != (n_assets,) or cov_arr.shape != (n_assets, n_assets):
        raise DomainValidationError("Dimensions of symbols, mu, and cov do not match.")

    bounds = _build_bounds(n_assets, cfg)
    w_min_vol = _solve_min_vol(cov_arr, bounds)
    min_vol_pt = _to_point(symbols, w_min_vol, mu_arr, cov_arr, cfg.risk_free_rate)

    w_max_sharpe = _solve_max_sharpe(mu_arr, cov_arr, cfg.risk_free_rate, bounds)
    max_sharpe_pt = _to_point(symbols, w_max_sharpe, mu_arr, cov_arr, cfg.risk_free_rate)

    w_max_ret = _solve_max_return(mu_arr, bounds)
    max_ret_val = float(w_max_ret @ mu_arr)

    # Trace upper (efficient) branch from min_vol return up to maximum feasible return.
    grid_low = min_vol_pt.expected_return
    grid_high = max(max_ret_val, grid_low)
    target_grid = np.linspace(grid_low, grid_high, cfg.n_points)

    frontier_points: list[PortfolioPoint] = []
    for r_tgt in target_grid:
        try:
            w_pt = _solve_min_vol(
                cov_arr,
                bounds,
                extra_constraints=[
                    {"type": "eq", "fun": lambda w, rt=r_tgt: float(w @ mu_arr) - rt}
                ],
            )
            frontier_points.append(_to_point(symbols, w_pt, mu_arr, cov_arr, cfg.risk_free_rate))
        except OptimizationError:
            continue

    tgt_ret_pt: PortfolioPoint | None = None
    if target_return is not None:
        w_tr = _solve_min_vol(
            cov_arr,
            bounds,
            extra_constraints=[
                {"type": "eq", "fun": lambda w, rt=target_return: float(w @ mu_arr) - rt}
            ],
        )
        tgt_ret_pt = _to_point(symbols, w_tr, mu_arr, cov_arr, cfg.risk_free_rate)

    tgt_risk_pt: PortfolioPoint | None = None
    if target_risk is not None:
        if target_risk <= 0:
            raise DomainValidationError("target_risk must be strictly positive.")
        if target_risk + 1e-6 < min_vol_pt.volatility:
            raise OptimizationError(
                f"target_risk ({target_risk:.4f}) is below minimum feasible volatility "
                f"({min_vol_pt.volatility:.4f})."
            )
        w_trk = _solve_max_return(mu_arr, bounds, cov=cov_arr, max_volatility=target_risk)
        tgt_risk_pt = _to_point(symbols, w_trk, mu_arr, cov_arr, cfg.risk_free_rate)

    return EfficientFrontierResult(
        min_volatility=min_vol_pt,
        max_sharpe=max_sharpe_pt,
        frontier_points=frontier_points,
        target_return_portfolio=tgt_ret_pt,
        target_risk_portfolio=tgt_risk_pt,
    )
