from decimal import Decimal

import pytest

from ms_financial_tools import (
    Portfolio,
    Position,
    RebalanceConfig,
    RebalanceMode,
    ResidualCashPolicy,
    Stock,
    TradeAction,
)
from ms_financial_tools.exceptions import DomainValidationError


def test_stock_current_price_updates_and_validates() -> None:
    meta = Stock("meta")
    assert meta.symbol == "META"
    with pytest.raises(DomainValidationError):
        meta.current_price()

    assert meta.current_price(Decimal("500.25")) == Decimal("500.25")
    assert meta.current_price() == Decimal("500.25")

    with pytest.raises(DomainValidationError):
        meta.current_price(0)
    with pytest.raises(DomainValidationError):
        meta.current_price(-10)


def test_fractional_rebalance_meta_aapl_exact() -> None:
    meta = Stock("META", "500")
    aapl = Stock("AAPL", "250")
    # Current value: META = 5000 (50%), AAPL = 5000 (50%), total = 10000
    # Target: META = 40% (4000 -> 8 sh), AAPL = 60% (6000 -> 24 sh)
    portfolio = Portfolio(
        positions=[Position(meta, Decimal("10")), Position(aapl, Decimal("20"))],
        allocated_stocks={meta: Decimal("0.40"), aapl: Decimal("0.60")},
    )

    result = portfolio.rebalance()
    by_sym = {o.symbol: o for o in result.orders}

    assert result.investable_value == Decimal("10000.00")
    assert by_sym["META"].action == TradeAction.SELL
    assert by_sym["META"].delta_shares == Decimal("-2.000000")
    assert by_sym["AAPL"].action == TradeAction.BUY
    assert by_sym["AAPL"].delta_shares == Decimal("4.000000")
    assert result.cash_after == Decimal("0.00")


def test_rebalance_liquidates_removed_stock_and_buys_new_target() -> None:
    meta = Stock("META", "500")
    msft = Stock("MSFT", "400")
    nvda = Stock("NVDA", "100")

    portfolio = Portfolio(
        positions=[Position(meta, Decimal("10")), Position(msft, Decimal("5"))],
        allocated_stocks={meta: Decimal("0.50"), nvda: Decimal("0.50")},
        price_catalog={"NVDA": nvda},
    )

    result = portfolio.rebalance()
    by_sym = {o.symbol: o for o in result.orders}

    assert by_sym["MSFT"].action == TradeAction.SELL
    assert by_sym["MSFT"].target_shares == Decimal("0")
    assert by_sym["NVDA"].action == TradeAction.BUY
    assert by_sym["NVDA"].target_shares == Decimal("35.000000")


def test_whole_shares_keep_cash_vs_greedy_allocate() -> None:
    a = Stock("AAA", "300")
    b = Stock("BBB", "120")
    portfolio = Portfolio(
        positions=[Position(a, Decimal("0")), Position(b, Decimal("0"))],
        allocated_stocks={a: Decimal("0.50"), b: Decimal("0.50")},
        cash=Decimal("1000"),
    )

    keep = portfolio.rebalance(
        config=RebalanceConfig(
            mode=RebalanceMode.WHOLE_SHARES,
            residual_cash_policy=ResidualCashPolicy.KEEP_CASH,
        )
    )
    greedy = portfolio.rebalance(
        config=RebalanceConfig(
            mode=RebalanceMode.WHOLE_SHARES,
            residual_cash_policy=ResidualCashPolicy.GREEDY_ALLOCATE,
        )
    )
    assert greedy.cash_after <= keep.cash_after
    assert greedy.cash_after >= Decimal("0")


def test_drift_threshold_and_fees_and_cash_flow() -> None:
    meta = Stock("META", "500")
    aapl = Stock("AAPL", "500")
    portfolio = Portfolio(
        positions=[Position(meta, Decimal("10.1")), Position(aapl, Decimal("9.9"))],
        allocated_stocks={meta: Decimal("0.50"), aapl: Decimal("0.50")},
    )

    skipped = portfolio.rebalance(config=RebalanceConfig(drift_threshold=Decimal("0.02")))
    assert set(skipped.skipped_symbols) == {"META", "AAPL"}
    assert skipped.buy_orders == []
    assert skipped.sell_orders == []

    with_fees = portfolio.rebalance(
        cash_flow=Decimal("1000"),
        config=RebalanceConfig(commission_bps=Decimal("10"), fixed_fee=Decimal("1.00")),
    )
    assert with_fees.investable_value == Decimal("11000.00")
    assert with_fees.total_estimated_fees > Decimal("0")


def test_invalid_allocations_raise() -> None:
    with pytest.raises(DomainValidationError):
        Portfolio(
            positions=[Position(Stock("META", "500"), Decimal("1"))],
            allocated_stocks={"META": Decimal("0.70")},
        )
