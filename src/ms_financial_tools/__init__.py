"""ms-financial-tools: Portfolio management and quantitative analysis toolkit.

The package is intentionally framework-agnostic at its core (``domain/``) so it
can run unchanged inside the local FastAPI microservice, standalone CLI scripts,
or Google Colab notebooks.
"""

from ms_financial_tools.domain.portfolio import (
    Portfolio,
    Position,
    RebalanceConfig,
    RebalanceMode,
    RebalanceResult,
    ResidualCashPolicy,
    Stock,
    TradeAction,
    TradeOrder,
)

__all__ = [
    "Portfolio",
    "Position",
    "RebalanceConfig",
    "RebalanceMode",
    "RebalanceResult",
    "ResidualCashPolicy",
    "Stock",
    "TradeAction",
    "TradeOrder",
]

__version__ = "0.1.0"
