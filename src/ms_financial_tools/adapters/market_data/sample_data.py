"""Deterministic offline sample datasets for local demos, tests, and Swagger."""

from __future__ import annotations

import numpy as np
import pandas as pd

SAMPLE_PORTFOLIO_SNAPSHOT = {
    "holdings": [
        {"symbol": "META", "shares": 10.0, "current_price": 580.0},
        {"symbol": "AAPL", "shares": 15.0, "current_price": 230.0},
        {"symbol": "MSFT", "shares": 2.0, "current_price": 420.0},
    ],
    "target_allocations": {
        "META": 0.40,
        "AAPL": 0.60,
    },
    "cash": 500.0,
}


def generate_sample_price_history(
    *,
    n_days: int = 252,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a reproducible correlated daily price series for 4 liquid stocks."""
    rng = np.random.default_rng(seed)
    symbols = ["META", "AAPL", "MSFT", "NVDA"]
    start_prices = np.array([500.0, 190.0, 380.0, 95.0], dtype=float)
    annual_mu = np.array([0.16, 0.12, 0.14, 0.24], dtype=float)
    annual_vol = np.array([0.30, 0.22, 0.24, 0.42], dtype=float)

    corr = np.array(
        [
            [1.00, 0.55, 0.60, 0.62],
            [0.55, 1.00, 0.68, 0.52],
            [0.60, 0.68, 1.00, 0.58],
            [0.62, 0.52, 0.58, 1.00],
        ],
        dtype=float,
    )
    cov_ann = np.outer(annual_vol, annual_vol) * corr
    dt = 1.0 / 252.0
    chol = np.linalg.cholesky(cov_ann)
    drift = (annual_mu - 0.5 * np.diag(cov_ann)) * dt

    z = rng.standard_normal((n_days - 1, len(symbols)))
    log_rets = drift + np.sqrt(dt) * (z @ chol.T)
    prices = np.empty((n_days, len(symbols)), dtype=float)
    prices[0] = start_prices
    prices[1:] = start_prices * np.exp(np.cumsum(log_rets, axis=0))

    dates = pd.bdate_range(end="2026-12-24", periods=n_days)
    return pd.DataFrame(np.round(prices, 2), index=dates, columns=symbols)
