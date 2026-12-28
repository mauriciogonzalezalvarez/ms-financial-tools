"""Abstract MarketDataProvider port (Hexagonal Architecture)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import pandas as pd


class MarketDataProvider(Protocol):
    """Port implemented by mock, file-backed, or external market data adapters."""

    def get_latest_prices(self, symbols: Sequence[str]) -> dict[str, float]:
        """Return latest available positive price per ticker symbol."""
        ...

    def get_price_history(
        self,
        symbols: Sequence[str],
        *,
        period: str = "2y",
    ) -> pd.DataFrame:
        """Return aligned historical closing prices indexed by date."""
        ...
