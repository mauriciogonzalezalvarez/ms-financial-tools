"""Portfolio performance, risk metrics, and correlation/covariance reporting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ms_financial_tools.domain.analytics.statistics import (
    CovarianceMethod,
    compute_returns,
    cov_to_corr,
    estimate_covariance,
)
from ms_financial_tools.exceptions import DomainValidationError


@dataclass(frozen=True)
class MetricsResult:
    """Comprehensive risk-adjusted performance summary."""

    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    var_95_daily: float
    cvar_95_daily: float
    beta: float | None
    alpha: float | None
    correlation_matrix: dict[str, dict[str, float]]
    covariance_matrix: dict[str, dict[str, float]]


def compute_max_drawdown(equity_curve: np.ndarray) -> float:
    """Compute maximum peak-to-trough drawdown as a negative fraction (e.g., -0.25)."""
    arr = np.asarray(equity_curve, dtype=float)
    running_max = np.maximum.accumulate(arr)
    drawdowns = (arr / np.maximum(running_max, 1e-18)) - 1.0
    return float(np.min(drawdowns))


def compute_portfolio_metrics(
    *,
    prices: pd.DataFrame,
    weights: dict[str, float],
    benchmark_prices: pd.Series | None = None,
    annualization_factor: int = 252,
    risk_free_rate: float = 0.04,
    covariance_method: CovarianceMethod = "ledoit_wolf",
) -> MetricsResult:
    """Compute Sharpe, Sortino, Calmar, Max Drawdown, CAGR, Beta/Alpha, and matrices."""
    symbols = list(prices.columns)
    w = np.array([float(weights.get(sym, 0.0)) for sym in symbols], dtype=float)
    if abs(w.sum() - 1.0) > 1e-3:
        raise DomainValidationError(f"weights must sum to 1.0 (±0.001), got {w.sum():.6f}.")

    returns_df = compute_returns(prices, return_type="simple")
    port_rets = returns_df.to_numpy(dtype=float) @ w
    n_obs = len(port_rets)
    equity = np.concatenate(([1.0], np.cumprod(1.0 + port_rets)))

    total_ret = float(equity[-1] - 1.0)
    years = max(n_obs / float(annualization_factor), 1e-9)
    cagr = float(equity[-1] ** (1.0 / years) - 1.0) if equity[-1] > 0 else -1.0

    daily_rf = risk_free_rate / float(annualization_factor)
    excess = port_rets - daily_rf
    ann_vol = float(np.std(port_rets, ddof=1) * np.sqrt(annualization_factor)) if n_obs > 1 else 0.0
    ann_mean = float(np.mean(port_rets) * annualization_factor)
    sharpe = (ann_mean - risk_free_rate) / ann_vol if ann_vol > 1e-12 else 0.0

    downside = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)) * np.sqrt(annualization_factor))
    sortino = (ann_mean - risk_free_rate) / downside_dev if downside_dev > 1e-12 else 0.0

    max_dd = compute_max_drawdown(equity)
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0

    q05 = float(np.percentile(port_rets, 5))
    tail = port_rets[port_rets <= q05]
    var_95 = max(0.0, -q05)
    cvar_95 = max(0.0, -float(tail.mean())) if tail.size > 0 else var_95

    beta: float | None = None
    alpha: float | None = None
    if benchmark_prices is not None and len(benchmark_prices) == len(prices):
        bm_rets = benchmark_prices.pct_change().dropna().to_numpy(dtype=float)
        if len(bm_rets) == len(port_rets):
            bm_var = float(np.var(bm_rets, ddof=1)) if len(bm_rets) > 1 else 0.0
            if bm_var > 1e-12:
                cov_pb = float(np.cov(port_rets, bm_rets, ddof=1)[0, 1])
                beta = cov_pb / bm_var
                bm_ann = float(np.mean(bm_rets) * annualization_factor)
                alpha = (ann_mean - risk_free_rate) - beta * (bm_ann - risk_free_rate)

    cov_mat = estimate_covariance(
        returns_df,
        method=covariance_method,
        annualization_factor=annualization_factor,
    )
    corr_mat = cov_to_corr(cov_mat)

    def _to_nested(mat: np.ndarray) -> dict[str, dict[str, float]]:
        return {
            r_sym: {c_sym: round(float(mat[i, j]), 6) for j, c_sym in enumerate(symbols)}
            for i, r_sym in enumerate(symbols)
        }

    return MetricsResult(
        total_return=total_ret,
        cagr=cagr,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        max_drawdown=max_dd,
        var_95_daily=var_95,
        cvar_95_daily=cvar_95,
        beta=beta,
        alpha=alpha,
        correlation_matrix=_to_nested(corr_mat),
        covariance_matrix=_to_nested(cov_mat),
    )
