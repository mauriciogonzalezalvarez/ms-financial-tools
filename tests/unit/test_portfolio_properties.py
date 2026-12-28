from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from ms_financial_tools import Portfolio, Position, RebalanceConfig, RebalanceMode, Stock


@settings(max_examples=40, deadline=None)
@given(
    meta_shares=st.integers(min_value=0, max_value=500),
    aapl_shares=st.integers(min_value=0, max_value=500),
    meta_price=st.integers(min_value=10, max_value=1000),
    aapl_price=st.integers(min_value=10, max_value=1000),
    cash=st.integers(min_value=0, max_value=50_000),
    meta_pct=st.integers(min_value=1, max_value=99),
)
def test_rebalance_cash_and_weight_invariants(
    meta_shares: int,
    aapl_shares: int,
    meta_price: int,
    aapl_price: int,
    cash: int,
    meta_pct: int,
) -> None:
    meta = Stock("META", meta_price)
    aapl = Stock("AAPL", aapl_price)
    w_meta = Decimal(meta_pct) / Decimal(100)
    w_aapl = Decimal(1) - w_meta

    portfolio = Portfolio(
        positions=[Position(meta, Decimal(meta_shares)), Position(aapl, Decimal(aapl_shares))],
        allocated_stocks={meta: w_meta, aapl: w_aapl},
        cash=Decimal(cash),
    )

    result = portfolio.rebalance(config=RebalanceConfig(mode=RebalanceMode.WHOLE_SHARES))
    # Cash after whole-share rebalance must never go negative.
    assert result.cash_after >= Decimal("0")
    # Every order must preserve non-negative target shares.
    for order in result.orders:
        assert order.target_shares >= Decimal("0")
    # Post-rebalance invested weights sum to <= 1.0 (cash covers any residual).
    assert sum(result.post_rebalance_weights.values(), Decimal("0")) <= Decimal("1.0001")
