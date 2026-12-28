"""Normalize uploaded CSV, XLSX, and JSON price files into the standard schema.

Supported layouts:
  1. **Wide**: ``date, META, AAPL, MSFT`` (one column per ticker).
  2. **Long**: ``date, symbol, price`` (or ``ticker`` / ``close`` aliases).
  3. **JSON**: either ``{"dates": [...], "prices": {"META": [...], ...}}``,
     a list of row records matching wide/long, or a dict of ``{ticker: [...]}``.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ms_financial_tools.exceptions import DataParsingError

_DATE_ALIASES = ("date", "timestamp", "datetime", "fecha")
_SYMBOL_ALIASES = ("symbol", "ticker", "asset", "activo")
_PRICE_ALIASES = ("price", "close", "adj_close", "adj close", "precio")


@dataclass(frozen=True)
class NormalizedMarketData:
    """Standard JSON-serializable price matrix shared by the API and Google Colab."""

    source_filename: str
    detected_format: str
    dates: list[str]
    symbols: list[str]
    prices: dict[str, list[float]]
    latest_prices: dict[str, float]
    row_count: int


def _find_col(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    lowered = {col.strip().lower(): col for col in columns}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    return None


def _normalize_dataframe(df: pd.DataFrame, *, source_filename: str) -> tuple[pd.DataFrame, str]:
    if df.empty:
        raise DataParsingError("Uploaded file contains no rows.")

    cols = [str(c).strip() for c in df.columns]
    df = df.copy()
    df.columns = cols

    date_col = _find_col(cols, _DATE_ALIASES)
    sym_col = _find_col(cols, _SYMBOL_ALIASES)
    price_col = _find_col(cols, _PRICE_ALIASES)

    if sym_col is not None and price_col is not None:
        # Long format: pivot into wide matrix (date x symbol).
        if date_col is None:
            df["_row_idx"] = range(len(df))
            date_col = "_row_idx"
        long_df = df[[date_col, sym_col, price_col]].copy()
        long_df[sym_col] = long_df[sym_col].astype(str).str.strip().str.upper()
        long_df[price_col] = pd.to_numeric(long_df[price_col], errors="coerce")
        pivoted = long_df.pivot_table(
            index=date_col,
            columns=sym_col,
            values=price_col,
            aggfunc="last",
        ).sort_index()
        detected = "long"
        wide_df = pivoted
    else:
        # Wide format: optional date column + one numeric column per ticker.
        wide_df = df.copy()
        if date_col is not None:
            wide_df = wide_df.set_index(date_col)
            try:
                wide_df.index = pd.to_datetime(wide_df.index)
                wide_df = wide_df.sort_index()
            except Exception:
                pass
        wide_df.columns = [str(c).strip().upper() for c in wide_df.columns]
        detected = "wide"

    wide_df = wide_df.apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if wide_df.shape[0] < 2 or wide_df.shape[1] < 1:
        raise DataParsingError(
            f"File '{source_filename}' must contain at least 2 valid aligned rows "
            "and 1 asset column."
        )
    if (wide_df.to_numpy() <= 0).any():
        raise DataParsingError(f"File '{source_filename}' contains non-positive prices.")

    return wide_df, detected


def _df_to_normalized(
    wide_df: pd.DataFrame,
    *,
    source_filename: str,
    detected_format: str,
) -> NormalizedMarketData:
    if isinstance(wide_df.index, pd.DatetimeIndex):
        dates = [d.strftime("%Y-%m-%d") for d in wide_df.index]
    else:
        dates = [str(idx) for idx in wide_df.index]

    symbols = [str(c).strip().upper() for c in wide_df.columns]
    prices: dict[str, list[float]] = {
        sym: [round(float(v), 6) for v in wide_df[sym].tolist()] for sym in symbols
    }
    latest_prices: dict[str, float] = {sym: prices[sym][-1] for sym in symbols}

    return NormalizedMarketData(
        source_filename=source_filename,
        detected_format=detected_format,
        dates=dates,
        symbols=symbols,
        prices=prices,
        latest_prices=latest_prices,
        row_count=len(dates),
    )


def parse_market_data_bytes(
    content: bytes,
    *,
    filename: str,
    max_size_mb: int = 10,
) -> NormalizedMarketData:
    """Parse raw bytes from CSV, XLSX, or JSON into ``NormalizedMarketData``."""
    if not content:
        raise DataParsingError("Uploaded file is empty.")
    max_bytes = max_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise DataParsingError(f"Uploaded file exceeds maximum allowed size of {max_size_mb} MB.")

    lower_name = filename.lower()
    try:
        if lower_name.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content))
            wide_df, detected = _normalize_dataframe(df, source_filename=filename)
            return _df_to_normalized(
                wide_df, source_filename=filename, detected_format=f"csv_{detected}"
            )

        if lower_name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(content))
            wide_df, detected = _normalize_dataframe(df, source_filename=filename)
            return _df_to_normalized(
                wide_df, source_filename=filename, detected_format=f"xlsx_{detected}"
            )

        if lower_name.endswith(".json"):
            payload: Any = json.loads(content.decode("utf-8"))
            if (
                isinstance(payload, dict)
                and "prices" in payload
                and isinstance(payload["prices"], dict)
            ):
                df = pd.DataFrame(payload["prices"])
                if "dates" in payload and len(payload["dates"]) == len(df):
                    df["date"] = payload["dates"]
                wide_df, _ = _normalize_dataframe(df, source_filename=filename)
                return _df_to_normalized(
                    wide_df, source_filename=filename, detected_format="json_standard"
                )
            if isinstance(payload, list):
                df = pd.DataFrame(payload)
                wide_df, detected = _normalize_dataframe(df, source_filename=filename)
                return _df_to_normalized(
                    wide_df, source_filename=filename, detected_format=f"json_{detected}"
                )
            if isinstance(payload, dict):
                df = pd.DataFrame(payload)
                wide_df, _ = _normalize_dataframe(df, source_filename=filename)
                return _df_to_normalized(
                    wide_df, source_filename=filename, detected_format="json_wide"
                )
            raise DataParsingError("Unsupported JSON structure for market data.")

    except DataParsingError:
        raise
    except Exception as exc:
        raise DataParsingError(f"Failed to parse '{filename}': {exc}") from exc

    raise DataParsingError(
        f"Unsupported file extension for '{filename}'. Allowed: .csv, .xlsx, .xls, .json."
    )
