"""Value objects and configuration models for portfolio rebalancing."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum

from ms_financial_tools.domain.portfolio.stock import Stock, to_decimal
from ms_financial_tools.exceptions import DomainValidationError


class RebalanceMode(StrEnum):
    """Share rounding mode for rebalance orders."""

    FRACTIONAL = "fractional"
    WHOLE_SHARES = "whole_shares"


class ResidualCashPolicy(StrEnum):
    """How to treat leftover cash when ``mode == WHOLE_SHARES``."""

    KEEP_CASH = "keep_cash"
    GREEDY_ALLOCATE = "greedy_allocate"


class TradeAction(StrEnum):
    """Direction of a rebalance trade order."""

    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass(frozen=True)
class RebalanceConfig:
    """Parameterized rules governing a portfolio rebalance computation.

    Defaults can come from ``config/financial_defaults.yaml`` (level 1),
    a ``Portfolio`` instance override (level 2), or a per-call override (level 3).
    """

    mode: RebalanceMode = RebalanceMode.FRACTIONAL
    residual_cash_policy: ResidualCashPolicy = ResidualCashPolicy.KEEP_CASH
    drift_threshold: Decimal = Decimal("0")
    min_trade_amount: Decimal = Decimal("0")
    commission_bps: Decimal = Decimal("0")
    fixed_fee: Decimal = Decimal("0")
    allocation_tolerance: Decimal = Decimal("0.0001")
    share_precision: Decimal = Decimal("0.000001")
    currency_precision: Decimal = Decimal("0.01")

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "drift_threshold", to_decimal(self.drift_threshold, field_name="drift_threshold")
        )
        object.__setattr__(
            self,
            "min_trade_amount",
            to_decimal(self.min_trade_amount, field_name="min_trade_amount"),
        )
        object.__setattr__(
            self, "commission_bps", to_decimal(self.commission_bps, field_name="commission_bps")
        )
        object.__setattr__(self, "fixed_fee", to_decimal(self.fixed_fee, field_name="fixed_fee"))
        object.__setattr__(
            self,
            "allocation_tolerance",
            to_decimal(self.allocation_tolerance, field_name="allocation_tolerance"),
        )
        if not (Decimal("0") <= self.drift_threshold <= Decimal("1")):
            raise DomainValidationError("drift_threshold must be between 0 and 1.")
        if self.min_trade_amount < Decimal("0"):
            raise DomainValidationError("min_trade_amount must be >= 0.")
        if self.commission_bps < Decimal("0"):
            raise DomainValidationError("commission_bps must be >= 0.")
        if self.fixed_fee < Decimal("0"):
            raise DomainValidationError("fixed_fee must be >= 0.")
        if self.allocation_tolerance <= Decimal("0"):
            raise DomainValidationError("allocation_tolerance must be > 0.")


@dataclass(frozen=True)
class Position:
    """A holding of a ``Stock`` and the number of shares currently owned."""

    stock: Stock
    shares: Decimal

    def __post_init__(self) -> None:
        normalized_shares = to_decimal(self.shares, field_name=f"{self.stock.symbol}.shares")
        if normalized_shares < Decimal("0"):
            raise DomainValidationError(
                f"Shares for '{self.stock.symbol}' must be >= 0 "
                "(short holdings not supported in core)."
            )
        object.__setattr__(self, "shares", normalized_shares)

    def market_value(self) -> Decimal:
        """Compute current market value using ``stock.current_price()``."""
        return self.shares * self.stock.current_price()


@dataclass(frozen=True)
class TradeOrder:
    """Instruction produced by ``Portfolio.rebalance()`` for a single ticker."""

    symbol: str
    action: TradeAction
    price: Decimal
    current_shares: Decimal
    target_shares: Decimal
    delta_shares: Decimal
    current_value: Decimal
    target_value: Decimal
    trade_value: Decimal
    current_weight: Decimal
    target_weight: Decimal
    weight_drift: Decimal
    estimated_fee: Decimal
    reason: str


@dataclass(frozen=True)
class RebalanceResult:
    """Complete, auditable output of a portfolio rebalance calculation."""

    total_value_before: Decimal
    cash_before: Decimal
    cash_flow: Decimal
    investable_value: Decimal
    cash_after: Decimal
    total_buy_value: Decimal
    total_sell_value: Decimal
    total_estimated_fees: Decimal
    mode: RebalanceMode
    residual_cash_policy: ResidualCashPolicy
    orders: list[TradeOrder] = field(default_factory=list)
    buy_orders: list[TradeOrder] = field(default_factory=list)
    sell_orders: list[TradeOrder] = field(default_factory=list)
    skipped_symbols: list[str] = field(default_factory=list)
    post_rebalance_weights: dict[str, Decimal] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
