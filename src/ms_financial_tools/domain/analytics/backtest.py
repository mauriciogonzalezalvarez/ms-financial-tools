"""Historical portfolio backtesting engine with configurable rebalance schedules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ms_financial_tools.domain.analytics.metrics import compute_max_drawdown
from ms_financial_tools.exceptions import DomainValidationError

RebalanceFrequency = Literal["none", "monthly", "quarterly", "yearly", "threshold"]


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration for a historical portfolio backtest."""

    initial_value: float = 10_000.0
    rebalance_frequency: RebalanceFrequency = "quarterly"
    drift_threshold: float = 0.05
    commission_bps: float = 0.0
    annualization_factor: int = 252
    risk_free_rate: float = 0.04


@dataclass(frozen=True)
class BacktestResult:
    """Equity curve, turnover, costs, and summary statistics for a backtest."""

    dates: list[str]
    equity_curve: list[float]
    final_value: float
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    rebalance_count: int
    total_turnover: float
    total_fees: float
    final_weights: dict[str, float]


def _should_rebalance(
    *,
    frequency: RebalanceFrequency,
    step: int,
    drift_threshold: float,
    current_weights: np.ndarray,
    target_weights: np.ndarray,
    dates: pd.DatetimeIndex | None,
) -> bool:
    if step == 0 or frequency == "none":
        return False
    if frequency == "threshold":
        return bool(np.max(np.abs(current_weights - target_weights)) >= drift_threshold)
    if dates is not None:
        prev_d = dates[step - 1]
        curr_d = dates[step]
        if frequency == "monthly":
            return (curr_d.year, curr_d.month) != (prev_d.year, prev_d.month)
        if frequency == "quarterly":
            return (curr_d.year, (curr_d.month - 1) // 3) != (
                prev_d.year,
                (prev_d.month - 1) // 3,
            )
        if frequency == "yearly":
            return curr_d.year != prev_d.year

    # Fallback when no DatetimeIndex is provided: trading-day step intervals.
    period_map = {"monthly": 21, "quarterly": 63, "yearly": 252}
    interval = period_map[frequency]
    return step % interval == 0


def run_backtest(
    *,
    prices: pd.DataFrame,
    target_weights: dict[str, float],
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Simulate a historical buy-and-hold or periodically rebalanced portfolio."""
    cfg = config or BacktestConfig()
    if cfg.initial_value <= 0:
        raise DomainValidationError("initial_value must be strictly positive.")

    symbols = list(prices.columns)
    w_tgt = np.array([float(target_weights.get(s, 0.0)) for s in symbols], dtype=float)
    if abs(w_tgt.sum() - 1.0) > 1e-3:
        raise DomainValidationError(
            f"target_weights must sum to 1.0 (±0.001), got {w_tgt.sum():.6f}."
        )

    price_vals = prices.to_numpy(dtype=float)
    n_obs = price_vals.shape[0]
    dt_index = prices.index if isinstance(prices.index, pd.DatetimeIndex) else None

    shares = (cfg.initial_value * w_tgt) / price_vals[0]
    equity = np.empty(n_obs, dtype=float)
    equity[0] = cfg.initial_value
    rebalance_count = 0
    total_turnover = 0.0
    total_fees = 0.0
    bps_rate = cfg.commission_bps / 10_000.0

    for t in range(1, n_obs):
        asset_vals = shares * price_vals[t]
        port_val = float(asset_vals.sum())
        curr_w = asset_vals / max(port_val, 1e-18)

        if _should_rebalance(
            frequency=cfg.rebalance_frequency,
            step=t,
            drift_threshold=cfg.drift_threshold,
            current_weights=curr_w,
            target_weights=w_tgt,
            dates=dt_index,
        ):
            target_vals = port_val * w_tgt
            traded_notional = float(np.abs(target_vals - asset_vals).sum())
            fee = traded_notional * bps_rate
            port_val_after_fee = max(port_val - fee, 0.0)
            shares = (port_val_after_fee * w_tgt) / price_vals[t]
            total_turnover += traded_notional / max(port_val, 1e-18)
            total_fees += fee
            rebalance_count += 1
            port_val = port_val_after_fee

        equity[t] = port_val

    final_vals = shares * price_vals[-1]
    final_val = float(final_vals.sum())
    final_w = final_vals / max(final_val, 1e-18)

    total_ret = (final_val / cfg.initial_value) - 1.0
    years = max((n_obs - 1) / float(cfg.annualization_factor), 1e-9)
    cagr = (final_val / cfg.initial_value) ** (1.0 / years) - 1.0 if final_val > 0 else -1.0
    period_rets = np.diff(equity) / np.maximum(equity[:-1], 1e-18)
    ann_vol = (
        float(np.std(period_rets, ddof=1) * np.sqrt(cfg.annualization_factor))
        if len(period_rets) > 1
        else 0.0
    )
    ann_mean = float(np.mean(period_rets) * cfg.annualization_factor)
    sharpe = (ann_mean - cfg.risk_free_rate) / ann_vol if ann_vol > 1e-12 else 0.0
    max_dd = compute_max_drawdown(equity)

    if dt_index is not None:
        date_labels = [d.strftime("%Y-%m-%d") for d in dt_index]
    else:
        date_labels = [str(i) for i in range(n_obs)]

    return BacktestResult(
        dates=date_labels,
        equity_curve=[round(float(v), 4) for v in equity],
        final_value=final_val,
        total_return=total_ret,
        cagr=cagr,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        rebalance_count=rebalance_count,
        total_turnover=total_turnover,
        total_fees=total_fees,
        final_weights={s: round(float(v), 8) for s, v in zip(symbols, final_w, strict=True)},
    )
