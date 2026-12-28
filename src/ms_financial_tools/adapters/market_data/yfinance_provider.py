"""Optional yfinance MarketDataProvider with simple local JSON disk caching.

Install the optional extra to enable live downloads:
    uv sync --extra market-data
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ms_financial_tools.exceptions import DataParsingError


class YFinanceMarketDataProvider:
    """Fetches closing prices from Yahoo Finance with TTL-based local caching."""

    def __init__(
        self, *, cache_dir: str = ".cache/market_data", cache_ttl_seconds: int = 3600
    ) -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_ttl = cache_ttl_seconds

    def _cache_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        return self._cache_dir / f"{digest}.json"

    def _read_cache(self, path: Path) -> pd.DataFrame | None:
        if not path.is_file() or self._cache_ttl <= 0:
            return None
        age = time.time() - path.stat().st_mtime
        if age > self._cache_ttl:
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        df = pd.DataFrame(raw["prices"], index=pd.to_datetime(raw["dates"]))
        return df

    def _write_cache(self, path: Path, df: pd.DataFrame) -> None:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "dates": [d.strftime("%Y-%m-%d") for d in df.index],
            "prices": {col: df[col].tolist() for col in df.columns},
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def get_price_history(
        self,
        symbols: Sequence[str],
        *,
        period: str = "2y",
    ) -> pd.DataFrame:
        norm = sorted({s.strip().upper() for s in symbols if s.strip()})
        if not norm:
            raise DataParsingError("At least one symbol is required.")
        cache_file = self._cache_path(f"{','.join(norm)}:{period}")
        cached = self._read_cache(cache_file)
        if cached is not None:
            return cached

        try:
            import yfinance as yf
        except ImportError as exc:
            raise DataParsingError(
                "yfinance is not installed. Run `uv sync --extra market-data` to enable it."
            ) from exc

        data = yf.download(norm, period=period, auto_adjust=True, progress=False)
        if data is None or data.empty:
            raise DataParsingError(f"No market data returned for symbols: {norm}.")
        closes = data.get("Close", data)
        if isinstance(closes, pd.Series):
            closes = closes.to_frame(name=norm[0])
        closes = closes.dropna(how="any")
        self._write_cache(cache_file, closes)
        return closes

    def get_latest_prices(self, symbols: Sequence[str]) -> dict[str, float]:
        history = self.get_price_history(symbols, period="5d")
        return {col: float(history[col].iloc[-1]) for col in history.columns}
