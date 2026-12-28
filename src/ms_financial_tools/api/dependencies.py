"""Shared FastAPI dependencies and market-input resolution helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ms_financial_tools.api.schemas import MarketInput
from ms_financial_tools.config import Settings
from ms_financial_tools.domain.analytics.statistics import (
    compute_returns,
    ensure_price_dataframe,
    estimate_covariance,
    estimate_mean_returns,
)
from ms_financial_tools.exceptions import DomainValidationError


@dataclass(frozen=True)
class ResolvedMarketStats:
    symbols: list[str]
    mu: np.ndarray | None
    cov: np.ndarray
    returns_df: pd.DataFrame | None


def resolve_market_stats(
    req: MarketInput,
    settings: Settings,
    *,
    require_mu: bool = True,
) -> ResolvedMarketStats:
    """Resolve ``(symbols, mu, cov, returns_df)`` from prices or direct arrays."""
    ann_factor = req.annualization_factor or settings.analytics.annualization_factor
    ret_type = req.return_type or settings.analytics.return_type
    cov_method = req.covariance_method or settings.analytics.covariance_method
    ewma_lam = req.ewma_lambda or settings.analytics.ewma_lambda

    if req.prices is not None:
        df = ensure_price_dataframe(req.prices, dates=req.dates)
        rets = compute_returns(df, return_type=ret_type)
        mu = estimate_mean_returns(rets, annualization_factor=ann_factor, return_type=ret_type)
        cov = estimate_covariance(
            rets,
            method=cov_method,
            annualization_factor=ann_factor,
            ewma_lambda=ewma_lam,
            psd_min_eigenvalue=settings.analytics.psd_min_eigenvalue,
        )
        return ResolvedMarketStats(
            symbols=list(df.columns),
            mu=mu,
            cov=cov,
            returns_df=rets,
        )

    if req.symbols is not None and req.cov is not None:
        symbols = [s.strip().upper() for s in req.symbols]
        cov = np.asarray(req.cov, dtype=float)
        if cov.shape != (len(symbols), len(symbols)):
            raise DomainValidationError("cov matrix shape must match symbols length.")
        mu_arr: np.ndarray | None = None
        if req.mu is not None:
            mu_arr = np.asarray(req.mu, dtype=float)
            if mu_arr.shape != (len(symbols),):
                raise DomainValidationError("mu vector length must match symbols length.")
        elif require_mu:
            raise DomainValidationError("Either 'prices' or ('symbols', 'mu', 'cov') is required.")
        return ResolvedMarketStats(
            symbols=symbols,
            mu=mu_arr,
            cov=cov,
            returns_df=None,
        )

    raise DomainValidationError("Provide either 'prices' or ('symbols', 'cov'[, 'mu']).")
