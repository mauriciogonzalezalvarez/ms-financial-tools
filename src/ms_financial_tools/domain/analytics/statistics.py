"""Return computation, covariance estimation, and matrix conditioning utilities.

All quantitative engines consume validated ``pandas.DataFrame`` price histories
or direct ``(mu, cov)`` arrays through these shared, stateless helpers so every
module applies consistent numerical safeguards (PSD repair, annualization,
Ledoit-Wolf shrinkage).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from ms_financial_tools.exceptions import DomainValidationError

ReturnType = Literal["simple", "log"]
CovarianceMethod = Literal["ledoit_wolf", "sample", "ewma"]


def ensure_price_dataframe(
    prices: pd.DataFrame | dict[str, Sequence[float]],
    *,
    dates: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Convert a price mapping or DataFrame into a clean, positive numeric DataFrame."""
    if isinstance(prices, pd.DataFrame):
        df = prices.copy()
    elif isinstance(prices, dict):
        if not prices:
            raise DomainValidationError("Price series cannot be empty.")
        df = pd.DataFrame(prices)
    else:
        raise DomainValidationError("Prices must be a DataFrame or dict[ticker, list[float]].")

    if df.shape[1] < 1:
        raise DomainValidationError("At least one asset price series is required.")
    if df.shape[0] < 2:
        raise DomainValidationError("At least two observations are required to compute returns.")

    df.columns = [str(col).strip().upper() for col in df.columns]
    if dates is not None:
        if len(dates) != len(df):
            raise DomainValidationError(
                f"Length of dates ({len(dates)}) does not match price rows ({len(df)})."
            )
        df.index = pd.to_datetime(list(dates))

    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if df.shape[0] < 2:
        raise DomainValidationError("Insufficient non-null aligned price rows (need >= 2).")
    if (df.to_numpy() <= 0).any():
        raise DomainValidationError("All asset prices must be strictly positive.")
    return df


def compute_returns(
    prices: pd.DataFrame,
    *,
    return_type: ReturnType = "simple",
) -> pd.DataFrame:
    """Compute period-over-period simple or logarithmic returns."""
    if return_type == "log":
        rets = np.log(prices / prices.shift(1)).dropna(how="any")
    elif return_type == "simple":
        rets = prices.pct_change().dropna(how="any")
    else:
        raise DomainValidationError(f"Unsupported return_type: {return_type!r}.")

    if rets.shape[0] < 1:
        raise DomainValidationError("Need at least 2 price rows to derive returns.")
    return rets


def repair_psd(matrix: np.ndarray, *, min_eigenvalue: float = 1e-8) -> np.ndarray:
    """Ensure symmetry and positive semi-definiteness via eigenvalue clipping.

    Numerical sample/EWMA covariance matrices can exhibit tiny negative
    eigenvalues due to floating-point rounding or short histories (T < N).
    Clipping eigenvalues to ``min_eigenvalue`` stabilizes Cholesky
    factorization and quadratic optimizers.
    """
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise DomainValidationError("Covariance matrix must be square (N x N).")
    if not np.all(np.isfinite(arr)):
        raise DomainValidationError("Covariance matrix contains non-finite values.")

    sym = 0.5 * (arr + arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, min_eigenvalue)
    repaired = (eigvecs * clipped) @ eigvecs.T
    return 0.5 * (repaired + repaired.T)


def estimate_mean_returns(
    returns: pd.DataFrame,
    *,
    annualization_factor: int = 252,
    return_type: ReturnType = "simple",
) -> np.ndarray:
    """Estimate annualized expected return vector ``mu``."""
    mean_period = returns.mean(axis=0).to_numpy(dtype=float)
    if return_type == "log":
        return mean_period * annualization_factor
    return mean_period * annualization_factor


def estimate_covariance(
    returns: pd.DataFrame,
    *,
    method: CovarianceMethod = "ledoit_wolf",
    annualization_factor: int = 252,
    ewma_lambda: float = 0.94,
    psd_min_eigenvalue: float = 1e-8,
) -> np.ndarray:
    """Estimate annualized covariance matrix using Ledoit-Wolf, sample, or EWMA."""
    x = returns.to_numpy(dtype=float)
    n_obs, n_assets = x.shape
    if n_obs < 2:
        raise DomainValidationError("Need at least 2 return observations for covariance.")

    if method == "ledoit_wolf":
        cov_period = LedoitWolf().fit(x).covariance_
    elif method == "sample":
        cov_period = np.cov(x, rowvar=False)
        if n_assets == 1:
            cov_period = np.array([[float(cov_period)]], dtype=float)
    elif method == "ewma":
        if not (0.0 < ewma_lambda < 1.0):
            raise DomainValidationError("ewma_lambda must be strictly between 0 and 1.")
        centered = x - x.mean(axis=0, keepdims=True)
        # Exponentially decay older observations: most recent row has weight proportional to 1.
        powers = np.arange(n_obs - 1, -1, -1, dtype=float)
        weights = (1.0 - ewma_lambda) * (ewma_lambda**powers)
        weights /= weights.sum()
        cov_period = (centered * weights[:, None]).T @ centered
    else:
        raise DomainValidationError(f"Unsupported covariance method: {method!r}.")

    annualized = np.asarray(cov_period, dtype=float) * float(annualization_factor)
    return repair_psd(annualized, min_eigenvalue=psd_min_eigenvalue)


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    """Convert a covariance matrix to a correlation matrix safely."""
    arr = np.asarray(cov, dtype=float)
    std = np.sqrt(np.maximum(np.diag(arr), 1e-18))
    corr = arr / np.outer(std, std)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)
