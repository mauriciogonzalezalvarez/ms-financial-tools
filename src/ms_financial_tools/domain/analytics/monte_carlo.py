"""Monte Carlo portfolio simulation engine (GBM & Historical Block Bootstrap).

Supports two complementary stochastic engines:
  1. **Multivariate GBM** using Cholesky decomposition of the annualized
     covariance matrix (parametric, supports direct ``mu`` & ``cov`` inputs).
  2. **Historical Block Bootstrap** resampling contiguous blocks of empirical
     returns to preserve fat tails, volatility clustering, and cross-asset
     co-movements (non-parametric, requires return history).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ms_financial_tools.domain.analytics.statistics import repair_psd
from ms_financial_tools.exceptions import DomainValidationError

MonteCarloMethod = Literal["gbm", "block_bootstrap"]


@dataclass(frozen=True)
class MonteCarloConfig:
    """Configuration for Monte Carlo simulation runs."""

    n_simulations: int = 5_000
    horizon_days: int = 252
    annualization_factor: int = 252
    method: MonteCarloMethod = "gbm"
    block_size: int = 20
    percentiles: list[int] = field(default_factory=lambda: [5, 25, 50, 75, 95])
    confidence_level: float = 0.95
    seed: int | None = 42
    max_sample_paths: int = 20


@dataclass(frozen=True)
class MonteCarloResult:
    """Structured output returned by ``run_monte_carlo``."""

    method: MonteCarloMethod
    n_simulations: int
    horizon_days: int
    initial_value: float
    mean_terminal_value: float
    median_terminal_value: float
    std_terminal_value: float
    min_terminal_value: float
    max_terminal_value: float
    percentiles: dict[str, float]
    var_amount: float
    cvar_amount: float
    var_pct: float
    cvar_pct: float
    confidence_level: float
    probability_of_loss: float
    target_value: float | None
    probability_of_target: float | None
    percentile_paths: dict[str, list[float]]
    sample_paths: list[list[float]]
    seed: int | None


def _simulate_gbm_paths(
    *,
    initial_value: float,
    weights: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    horizon_days: int,
    n_simulations: int,
    annualization_factor: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate portfolio value paths via correlated multivariate GBM.

    Discrete log-return step:
        r_{t} = (mu - 0.5 * diag(Sigma)) * dt + sqrt(dt) * (L @ z_t)
    where ``L @ L.T == Sigma`` (Cholesky factor of the PSD-repaired covariance).
    """
    dt = 1.0 / float(annualization_factor)
    psd_cov = repair_psd(cov)
    chol = np.linalg.cholesky(psd_cov)
    drift = (mu - 0.5 * np.diag(psd_cov)) * dt
    sqrt_dt = np.sqrt(dt)
    n_assets = len(weights)

    # Asset wealth evolves multiplicatively, while portfolio rebalances daily to weights
    # (or equivalently, portfolio simple return each step is w^T (exp(r_i) - 1)).
    paths = np.empty((n_simulations, horizon_days + 1), dtype=float)
    paths[:, 0] = initial_value

    # Chunk across simulations to keep peak memory bounded on large local runs.
    chunk_size = min(n_simulations, 10_000)
    for start in range(0, n_simulations, chunk_size):
        end = min(start + chunk_size, n_simulations)
        batch = end - start
        z = rng.standard_normal((batch, horizon_days, n_assets))
        correlated = z @ chol.T
        log_asset_rets = drift[None, None, :] + sqrt_dt * correlated
        asset_simple_rets = np.expm1(log_asset_rets)
        port_rets = np.tensordot(asset_simple_rets, weights, axes=([2], [0]))
        paths[start:end, 1:] = initial_value * np.cumprod(1.0 + port_rets, axis=1)

    return paths


def _simulate_block_bootstrap_paths(
    *,
    initial_value: float,
    weights: np.ndarray,
    historical_returns: np.ndarray,
    horizon_days: int,
    n_simulations: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate portfolio paths via overlapping circular block bootstrap."""
    n_obs = historical_returns.shape[0]
    if n_obs < 2:
        raise DomainValidationError("historical_returns must have at least 2 observations.")
    eff_block = max(1, min(block_size, n_obs))
    port_hist = historical_returns @ weights

    n_blocks = int(np.ceil(horizon_days / eff_block))
    starts = rng.integers(0, n_obs, size=(n_simulations, n_blocks))
    offsets = np.arange(eff_block)

    # Wrap indices circularly to avoid edge bias at the end of history.
    idx = (starts[:, :, None] + offsets[None, None, :]) % n_obs
    idx = idx.reshape(n_simulations, n_blocks * eff_block)[:, :horizon_days]
    sampled_rets = port_hist[idx]

    paths = np.empty((n_simulations, horizon_days + 1), dtype=float)
    paths[:, 0] = initial_value
    paths[:, 1:] = initial_value * np.cumprod(np.maximum(1.0 + sampled_rets, 1e-9), axis=1)
    return paths


def run_monte_carlo(
    *,
    initial_value: float,
    weights: np.ndarray,
    mu: np.ndarray | None = None,
    cov: np.ndarray | None = None,
    historical_returns: np.ndarray | None = None,
    target_value: float | None = None,
    config: MonteCarloConfig | None = None,
) -> MonteCarloResult:
    """Run a reproducible portfolio Monte Carlo simulation."""
    cfg = config or MonteCarloConfig()
    if initial_value <= 0:
        raise DomainValidationError("initial_value must be strictly positive.")

    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) == 0:
        raise DomainValidationError("weights must be a non-empty 1D vector.")
    if abs(w.sum() - 1.0) > 1e-3:
        raise DomainValidationError(f"weights must sum to 1.0 (±0.001), got {w.sum():.6f}.")

    rng = np.random.default_rng(cfg.seed)

    if cfg.method == "gbm":
        if mu is None or cov is None:
            raise DomainValidationError("GBM Monte Carlo requires both 'mu' and 'cov'.")
        mu_arr = np.asarray(mu, dtype=float)
        cov_arr = np.asarray(cov, dtype=float)
        if mu_arr.shape != (len(w),) or cov_arr.shape != (len(w), len(w)):
            raise DomainValidationError("Dimensions of weights, mu, and cov do not match.")
        paths = _simulate_gbm_paths(
            initial_value=initial_value,
            weights=w,
            mu=mu_arr,
            cov=cov_arr,
            horizon_days=cfg.horizon_days,
            n_simulations=cfg.n_simulations,
            annualization_factor=cfg.annualization_factor,
            rng=rng,
        )
    elif cfg.method == "block_bootstrap":
        if historical_returns is None:
            raise DomainValidationError(
                "block_bootstrap Monte Carlo requires 'historical_returns'."
            )
        hist = np.asarray(historical_returns, dtype=float)
        if hist.ndim != 2 or hist.shape[1] != len(w):
            raise DomainValidationError(
                "historical_returns must be a 2D array with columns matching weights."
            )
        paths = _simulate_block_bootstrap_paths(
            initial_value=initial_value,
            weights=w,
            historical_returns=hist,
            horizon_days=cfg.horizon_days,
            n_simulations=cfg.n_simulations,
            block_size=cfg.block_size,
            rng=rng,
        )
    else:
        raise DomainValidationError(f"Unsupported Monte Carlo method: {cfg.method!r}.")

    terminal = paths[:, -1]
    pnl = terminal - initial_value
    pnl_pct = pnl / initial_value

    pct_map: dict[str, float] = {}
    pct_paths: dict[str, list[float]] = {}
    for p in cfg.percentiles:
        key = f"p{p}"
        pct_map[key] = float(np.percentile(terminal, p))
        pct_paths[key] = [round(float(v), 4) for v in np.percentile(paths, p, axis=0)]

    # Tail loss convention: positive VaR/CVaR expresses magnitude of potential loss.
    alpha = 1.0 - cfg.confidence_level
    var_pnl = float(np.percentile(pnl, alpha * 100.0))
    tail_losses = pnl[pnl <= var_pnl]
    cvar_pnl = float(tail_losses.mean()) if tail_losses.size > 0 else var_pnl

    var_amount = max(0.0, -var_pnl)
    cvar_amount = max(0.0, -cvar_pnl)
    var_pct = var_amount / initial_value
    cvar_pct = cvar_amount / initial_value

    prob_loss = float(np.mean(pnl_pct < 0.0))
    prob_target: float | None = None
    if target_value is not None:
        prob_target = float(np.mean(terminal >= target_value))

    n_sample = min(cfg.max_sample_paths, paths.shape[0])
    sample_paths = [[round(float(v), 4) for v in row] for row in paths[:n_sample]]

    return MonteCarloResult(
        method=cfg.method,
        n_simulations=cfg.n_simulations,
        horizon_days=cfg.horizon_days,
        initial_value=float(initial_value),
        mean_terminal_value=float(terminal.mean()),
        median_terminal_value=float(np.median(terminal)),
        std_terminal_value=float(terminal.std(ddof=1)) if len(terminal) > 1 else 0.0,
        min_terminal_value=float(terminal.min()),
        max_terminal_value=float(terminal.max()),
        percentiles=pct_map,
        var_amount=var_amount,
        cvar_amount=cvar_amount,
        var_pct=var_pct,
        cvar_pct=cvar_pct,
        confidence_level=cfg.confidence_level,
        probability_of_loss=prob_loss,
        target_value=target_value,
        probability_of_target=prob_target,
        percentile_paths=pct_paths,
        sample_paths=sample_paths,
        seed=cfg.seed,
    )
