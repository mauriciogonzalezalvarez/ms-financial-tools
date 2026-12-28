"""Standalone CLI demo for the core Portfolio & Rebalance assignment.

Run with:
    uv run python examples/rebalance_demo.py
"""

from __future__ import annotations

from decimal import Decimal

from ms_financial_tools import (
    Portfolio,
    Position,
    RebalanceConfig,
    RebalanceMode,
    ResidualCashPolicy,
    Stock,
)


def main() -> None:
    # 1. Define Stock objects and supply their latest available price via current_price().
    meta = Stock("META")
    aapl = Stock("AAPL")
    msft = Stock("MSFT")  # Held today, but not in target allocation -> full SELL.
    nvda = Stock("NVDA")  # Not held today, but in target allocation -> new BUY.

    meta.current_price(Decimal("580.00"))
    aapl.current_price(Decimal("230.00"))
    msft.current_price(Decimal("420.00"))
    nvda.current_price(Decimal("135.00"))

    # 2. Construct the Portfolio with holdings + target allocations summing to 100%.
    portfolio = Portfolio(
        positions=[
            Position(meta, Decimal("10")),
            Position(aapl, Decimal("15")),
            Position(msft, Decimal("2")),
        ],
        allocated_stocks={
            meta: Decimal("0.35"),
            aapl: Decimal("0.50"),
            nvda: Decimal("0.15"),
        },
        cash=Decimal("500.00"),
    )

    print("=== 1) Fractional Rebalance (exact math) ===")
    frac_result = portfolio.rebalance()
    print(f"Total investable value: ${frac_result.investable_value:,.2f}")
    for order in frac_result.orders:
        print(
            f"  {order.action.value:<4} {order.symbol:<5} "
            f"delta={order.delta_shares:>10.4f} sh  value=${order.trade_value:>10,.2f}  "
            f"w: {order.current_weight:.2%} -> {order.target_weight:.2%}  ({order.reason})"
        )
    print(f"Cash after: ${frac_result.cash_after:,.2f}\n")

    print("=== 2) Whole-Shares Rebalance + Greedy Residual Cash + Fees ===")
    whole_cfg = RebalanceConfig(
        mode=RebalanceMode.WHOLE_SHARES,
        residual_cash_policy=ResidualCashPolicy.GREEDY_ALLOCATE,
        drift_threshold=Decimal("0.01"),
        commission_bps=Decimal("5"),
        fixed_fee=Decimal("1.00"),
    )
    whole_result = portfolio.rebalance(cash_flow=Decimal("1000.00"), config=whole_cfg)
    print(f"Total investable value (incl. $1,000 deposit): ${whole_result.investable_value:,.2f}")
    for order in whole_result.orders:
        print(
            f"  {order.action.value:<4} {order.symbol:<5} "
            f"delta={order.delta_shares:>6} sh  value=${order.trade_value:>10,.2f}  "
            f"fee=${order.estimated_fee:>6,.2f}  ({order.reason})"
        )
    print(f"Cash after: ${whole_result.cash_after:,.2f}")
    for note in whole_result.notes:
        print(f"  Note: {note}")


if __name__ == "__main__":
    main()
