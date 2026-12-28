"""Portfolio aggregate and rebalancing engine.

Thinking Process & Design Rationale
-----------------------------------
1. **Inputs & Universe Reconciliation**:
   A real portfolio may hold stocks that are no longer in the target allocation
   (must be fully sold -> target weight 0%), and the target allocation may
   include stocks not yet held in the portfolio (must be bought -> current
   shares 0). Therefore, the rebalance universe is always the *union*:
       U = keys(holdings) ∪ keys(target_allocations)

2. **Valuation Basis**:
   Total investable value before fees is:
       V = Σ_{i ∈ U} (shares_i * price_i) + cash + cash_flow
   where ``cash_flow`` can be positive (new deposit) or negative (withdrawal).
   If ``V < 0``, the withdrawal exceeds portfolio value and we fail loudly.

3. **Target vs Current Drift**:
   For each stock ``i ∈ U``:
       current_value_i = shares_i * price_i
       current_weight_i = current_value_i / V   (0 if V == 0)
       target_value_i = V * target_weight_i
       weight_drift_i = target_weight_i - current_weight_i
   Notice the sign convention:
     - ``weight_drift_i > 0`` -> underweight -> candidate **BUY**
     - ``weight_drift_i < 0`` -> overweight  -> candidate **SELL**

4. **Filtering Rules (Noise & Cost Control)**:
   - ``drift_threshold``: skips trades where ``|weight_drift_i| < drift_threshold``
     to avoid churning around minor market moves.
   - ``min_trade_amount``: skips trades whose gross dollar value is below the
     configured floor (except full liquidations of removed assets when cash
     policy demands exiting).

5. **Rounding Modes**:
   - ``FRACTIONAL``: exact mathematical target ``target_value_i / price_i``
     quantized to ``share_precision`` (default 6 decimals).
   - ``WHOLE_SHARES``: ``floor(target_shares_i)`` so we never overspend cash.
     When ``residual_cash_policy == GREEDY_ALLOCATE``, leftover cash is spent
     iteratively purchasing 1 whole share of the most underweight affordable
     target stock (minimizing post-trade tracking error without borrowing).

6. **Transaction Costs (Single-Pass Estimate)**:
   Each executed trade incurs ``fee = |trade_value| * (commission_bps / 10_000) + fixed_fee``.
   Cash after rebalance reflects net cash flow minus buys, plus sells, minus fees.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

from ms_financial_tools.domain.portfolio.models import (
    Position,
    RebalanceConfig,
    RebalanceMode,
    RebalanceResult,
    ResidualCashPolicy,
    TradeAction,
    TradeOrder,
)
from ms_financial_tools.domain.portfolio.stock import PriceInput, Stock, to_decimal
from ms_financial_tools.exceptions import DomainValidationError

_BPS_DIVISOR = Decimal("10000")


class Portfolio:
    """Manages a collection of held ``Stock`` positions and target allocations."""

    def __init__(
        self,
        positions: list[Position] | Mapping[str, Position] | None = None,
        allocated_stocks: Mapping[Stock | str, PriceInput] | None = None,
        *,
        cash: PriceInput = Decimal("0"),
        default_config: RebalanceConfig | None = None,
        price_catalog: Mapping[str, Stock] | None = None,
    ) -> None:
        self._config = default_config or RebalanceConfig()
        self._cash = to_decimal(cash, field_name="cash")
        if self._cash < Decimal("0"):
            raise DomainValidationError("Initial portfolio cash must be >= 0.")

        # Map symbol -> Position for O(1) lookup and deduplication.
        self._positions: dict[str, Position] = {}
        # Map symbol -> Stock so target-only symbols retain their Stock reference and price.
        self._stocks: dict[str, Stock] = {}

        if price_catalog:
            for symbol, stock in price_catalog.items():
                self._stocks[symbol.strip().upper()] = stock

        if positions is not None:
            iterable = positions.values() if isinstance(positions, Mapping) else positions
            for pos in iterable:
                self.add_position(pos)

        self._target_allocations: dict[str, Decimal] = {}
        if allocated_stocks is not None:
            self.set_allocations(allocated_stocks)

    @property
    def cash(self) -> Decimal:
        return self._cash

    @property
    def positions(self) -> dict[str, Position]:
        return dict(self._positions)

    @property
    def stocks(self) -> dict[str, Stock]:
        return dict(self._stocks)

    @property
    def target_allocations(self) -> dict[str, Decimal]:
        return dict(self._target_allocations)

    @property
    def default_config(self) -> RebalanceConfig:
        return self._config

    def add_position(self, position: Position) -> None:
        """Add or replace a held position, registering its ``Stock``."""
        symbol = position.stock.symbol
        if symbol in self._positions:
            combined_shares = self._positions[symbol].shares + position.shares
            self._positions[symbol] = Position(stock=position.stock, shares=combined_shares)
        else:
            self._positions[symbol] = position
        self._stocks[symbol] = position.stock

    def register_stock(self, stock: Stock) -> None:
        """Register a ``Stock`` (useful for target-only symbols not yet held)."""
        self._stocks[stock.symbol] = stock

    def set_allocations(self, allocated_stocks: Mapping[Stock | str, PriceInput]) -> None:
        """Set and validate target allocation weights (must sum to 1.0 within tolerance)."""
        if not allocated_stocks:
            raise DomainValidationError("Target allocations cannot be empty.")

        normalized: dict[str, Decimal] = {}
        for key, raw_weight in allocated_stocks.items():
            if isinstance(key, Stock):
                symbol = key.symbol
                self._stocks[symbol] = key
            else:
                symbol = str(key).strip().upper()
                if not symbol:
                    raise DomainValidationError("Allocation ticker symbol cannot be empty.")

            weight = to_decimal(raw_weight, field_name=f"allocation[{symbol}]")
            if weight < Decimal("0") or weight > Decimal("1"):
                raise DomainValidationError(
                    f"Allocation weight for '{symbol}' must be in [0, 1], got {weight}."
                )
            normalized[symbol] = normalized.get(symbol, Decimal("0")) + weight

        total_weight = sum(normalized.values(), Decimal("0"))
        if abs(total_weight - Decimal("1")) > self._config.allocation_tolerance:
            raise DomainValidationError(
                f"Target allocations must sum to 1.0 (±{self._config.allocation_tolerance}), "
                f"got {total_weight}."
            )
        self._target_allocations = normalized

    def update_price(self, symbol: str, last_price: PriceInput) -> Decimal:
        """Update the latest available price for a registered stock."""
        normalized = symbol.strip().upper()
        if normalized not in self._stocks:
            self._stocks[normalized] = Stock(normalized, last_price)
            return self._stocks[normalized].current_price()
        return self._stocks[normalized].current_price(last_price)

    def total_value(self) -> Decimal:
        """Return total portfolio market value (holdings + cash)."""
        holdings_value = sum((pos.market_value() for pos in self._positions.values()), Decimal("0"))
        return holdings_value + self._cash

    def _estimate_fee(self, abs_trade_value: Decimal, config: RebalanceConfig) -> Decimal:
        if abs_trade_value <= Decimal("0"):
            return Decimal("0")
        proportional = abs_trade_value * (config.commission_bps / _BPS_DIVISOR)
        return (proportional + config.fixed_fee).quantize(
            config.currency_precision, rounding=ROUND_HALF_UP
        )

    def rebalance(
        self,
        *,
        cash_flow: PriceInput = Decimal("0"),
        config: RebalanceConfig | None = None,
        latest_prices: Mapping[str, PriceInput] | None = None,
    ) -> RebalanceResult:
        """Compute buy and sell orders required to bring the portfolio to target allocation.

        Parameters
        ----------
        cash_flow:
            Optional deposit (> 0) or withdrawal (< 0) included in the rebalance.
        config:
            Optional per-call ``RebalanceConfig`` override (level 3 of cascade).
        latest_prices:
            Optional map of ``symbol -> last_price`` applied via
            ``Stock.current_price(last_price)`` before computing orders.
        """
        cfg = config or self._config
        if not self._target_allocations:
            raise DomainValidationError("Cannot rebalance without target allocations.")

        if latest_prices:
            for sym, price in latest_prices.items():
                self.update_price(sym, price)

        flow = to_decimal(cash_flow, field_name="cash_flow")
        universe = sorted(set(self._positions.keys()) | set(self._target_allocations.keys()))

        # Ensure every stock in the rebalance universe has a registered Stock & valid price.
        prices: dict[str, Decimal] = {}
        current_shares_map: dict[str, Decimal] = {}
        for symbol in universe:
            if symbol not in self._stocks:
                raise DomainValidationError(
                    f"Missing Stock/price for target symbol '{symbol}'. "
                    "Register it with a current_price before rebalancing."
                )
            prices[symbol] = self._stocks[symbol].current_price()
            current_shares_map[symbol] = (
                self._positions[symbol].shares if symbol in self._positions else Decimal("0")
            )

        holdings_value_before = sum(
            (current_shares_map[sym] * prices[sym] for sym in universe), Decimal("0")
        )
        total_value_before = holdings_value_before + self._cash
        investable_value = total_value_before + flow

        if investable_value < Decimal("0"):
            raise DomainValidationError(
                f"Cash withdrawal ({flow}) exceeds total portfolio value ({total_value_before})."
            )

        notes: list[str] = []
        if investable_value == Decimal("0"):
            notes.append("Portfolio has zero investable value; no trades generated.")
            return RebalanceResult(
                total_value_before=total_value_before.quantize(cfg.currency_precision),
                cash_before=self._cash.quantize(cfg.currency_precision),
                cash_flow=flow.quantize(cfg.currency_precision),
                investable_value=Decimal("0.00"),
                cash_after=Decimal("0.00"),
                total_buy_value=Decimal("0.00"),
                total_sell_value=Decimal("0.00"),
                total_estimated_fees=Decimal("0.00"),
                mode=cfg.mode,
                residual_cash_policy=cfg.residual_cash_policy,
                notes=notes,
            )

        # Step 1: Compute ideal target shares for every symbol in the union universe.
        target_shares_map: dict[str, Decimal] = {}
        skipped_symbols: list[str] = []
        reasons: dict[str, str] = {}

        for symbol in universe:
            price = prices[symbol]
            curr_shares = current_shares_map[symbol]
            curr_val = curr_shares * price
            curr_weight = curr_val / investable_value
            tgt_weight = self._target_allocations.get(symbol, Decimal("0"))
            tgt_val = investable_value * tgt_weight
            drift = tgt_weight - curr_weight

            # Case A: Asset is held but absent from target allocation -> exit fully.
            if tgt_weight == Decimal("0") and curr_shares > Decimal("0"):
                target_shares_map[symbol] = Decimal("0")
                reasons[symbol] = "Liquidate position outside target allocation."
                continue

            # Case B: Noise suppression via drift_threshold.
            if abs(drift) < cfg.drift_threshold:
                target_shares_map[symbol] = curr_shares
                skipped_symbols.append(symbol)
                reasons[symbol] = (
                    f"Within drift threshold ({abs(drift):.4%} < {cfg.drift_threshold:.4%})."
                )
                continue

            raw_target_shares = tgt_val / price
            if cfg.mode == RebalanceMode.WHOLE_SHARES:
                tgt_shares = raw_target_shares.to_integral_value(rounding=ROUND_DOWN)
            else:
                tgt_shares = raw_target_shares.quantize(cfg.share_precision, rounding=ROUND_HALF_UP)

            # Case C: Minimum trade notional filter.
            gross_trade_val = abs((tgt_shares - curr_shares) * price)
            if gross_trade_val < cfg.min_trade_amount:
                target_shares_map[symbol] = curr_shares
                skipped_symbols.append(symbol)
                reasons[symbol] = (
                    f"Below minimum trade amount "
                    f"({gross_trade_val:.2f} < {cfg.min_trade_amount:.2f})."
                )
                continue

            target_shares_map[symbol] = tgt_shares
            if curr_shares == Decimal("0") and tgt_shares > Decimal("0"):
                reasons[symbol] = "Initiate new position to meet target allocation."
            elif tgt_shares > curr_shares:
                reasons[symbol] = "Underweight relative to target allocation."
            elif tgt_shares < curr_shares:
                reasons[symbol] = "Overweight relative to target allocation."
            else:
                reasons[symbol] = "Already balanced."

        # Step 2: Optional greedy cash allocation in WHOLE_SHARES mode to reduce cash drag.
        if (
            cfg.mode == RebalanceMode.WHOLE_SHARES
            and cfg.residual_cash_policy == ResidualCashPolicy.GREEDY_ALLOCATE
        ):
            target_shares_map = self._greedy_allocate_residual_cash(
                universe=universe,
                prices=prices,
                current_shares_map=current_shares_map,
                target_shares_map=target_shares_map,
                investable_value=investable_value,
                flow=flow,
                config=cfg,
                notes=notes,
            )

        # Step 3: Build TradeOrder list and aggregate cash/fee totals.
        orders: list[TradeOrder] = []
        buy_orders: list[TradeOrder] = []
        sell_orders: list[TradeOrder] = []
        total_buy_value = Decimal("0")
        total_sell_value = Decimal("0")
        total_fees = Decimal("0")
        post_values: dict[str, Decimal] = {}

        for symbol in universe:
            price = prices[symbol]
            curr_shares = current_shares_map[symbol]
            tgt_shares = target_shares_map[symbol]
            delta_shares = tgt_shares - curr_shares
            curr_val = curr_shares * price
            tgt_val = investable_value * self._target_allocations.get(symbol, Decimal("0"))
            trade_val = delta_shares * price
            curr_weight = curr_val / investable_value
            tgt_weight = self._target_allocations.get(symbol, Decimal("0"))
            drift = tgt_weight - curr_weight
            post_values[symbol] = tgt_shares * price

            if delta_shares > Decimal("0"):
                action = TradeAction.BUY
                fee = self._estimate_fee(abs(trade_val), cfg)
                total_buy_value += trade_val
                total_fees += fee
            elif delta_shares < Decimal("0"):
                action = TradeAction.SELL
                fee = self._estimate_fee(abs(trade_val), cfg)
                total_sell_value += abs(trade_val)
                total_fees += fee
            else:
                action = TradeAction.HOLD
                fee = Decimal("0")

            order = TradeOrder(
                symbol=symbol,
                action=action,
                price=price,
                current_shares=curr_shares,
                target_shares=tgt_shares,
                delta_shares=delta_shares,
                current_value=curr_val.quantize(cfg.currency_precision, rounding=ROUND_HALF_UP),
                target_value=tgt_val.quantize(cfg.currency_precision, rounding=ROUND_HALF_UP),
                trade_value=trade_val.quantize(cfg.currency_precision, rounding=ROUND_HALF_UP),
                current_weight=curr_weight.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP),
                target_weight=tgt_weight.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP),
                weight_drift=drift.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP),
                estimated_fee=fee,
                reason=reasons.get(symbol, "Balanced."),
            )
            orders.append(order)
            if action == TradeAction.BUY:
                buy_orders.append(order)
            elif action == TradeAction.SELL:
                sell_orders.append(order)

        cash_after = self._cash + flow + total_sell_value - total_buy_value - total_fees
        post_weights = {
            sym: (val / investable_value).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP)
            for sym, val in post_values.items()
        }

        if cfg.mode == RebalanceMode.WHOLE_SHARES and cash_after > Decimal("0"):
            notes.append(
                f"Residual cash after whole-share rounding: "
                f"{cash_after.quantize(cfg.currency_precision, rounding=ROUND_HALF_UP)} "
                f"(policy={cfg.residual_cash_policy.value})."
            )
        if total_fees > Decimal("0"):
            notes.append(
                f"Estimated transaction fees: {total_fees.quantize(cfg.currency_precision)}."
            )

        return RebalanceResult(
            total_value_before=total_value_before.quantize(
                cfg.currency_precision, rounding=ROUND_HALF_UP
            ),
            cash_before=self._cash.quantize(cfg.currency_precision, rounding=ROUND_HALF_UP),
            cash_flow=flow.quantize(cfg.currency_precision, rounding=ROUND_HALF_UP),
            investable_value=investable_value.quantize(
                cfg.currency_precision, rounding=ROUND_HALF_UP
            ),
            cash_after=cash_after.quantize(cfg.currency_precision, rounding=ROUND_HALF_UP),
            total_buy_value=total_buy_value.quantize(
                cfg.currency_precision, rounding=ROUND_HALF_UP
            ),
            total_sell_value=total_sell_value.quantize(
                cfg.currency_precision, rounding=ROUND_HALF_UP
            ),
            total_estimated_fees=total_fees.quantize(
                cfg.currency_precision, rounding=ROUND_HALF_UP
            ),
            mode=cfg.mode,
            residual_cash_policy=cfg.residual_cash_policy,
            orders=orders,
            buy_orders=buy_orders,
            sell_orders=sell_orders,
            skipped_symbols=skipped_symbols,
            post_rebalance_weights=post_weights,
            notes=notes,
        )

    def _greedy_allocate_residual_cash(
        self,
        *,
        universe: list[str],
        prices: dict[str, Decimal],
        current_shares_map: dict[str, Decimal],
        target_shares_map: dict[str, Decimal],
        investable_value: Decimal,
        flow: Decimal,
        config: RebalanceConfig,
        notes: list[str],
    ) -> dict[str, Decimal]:
        """Iteratively buy 1 whole share of the most underweight affordable target stock."""
        updated = dict(target_shares_map)
        buy_val = Decimal("0")
        sell_val = Decimal("0")
        fees = Decimal("0")

        for sym in universe:
            delta = updated[sym] - current_shares_map[sym]
            trade_val = abs(delta * prices[sym])
            if delta > Decimal("0"):
                buy_val += trade_val
                fees += self._estimate_fee(trade_val, config)
            elif delta < Decimal("0"):
                sell_val += trade_val
                fees += self._estimate_fee(trade_val, config)

        residual_cash = self._cash + flow + sell_val - buy_val - fees
        allocated_extra = 0

        # Guard loop with a finite ceiling to guarantee termination on extreme inputs.
        for _ in range(10_000):
            candidates: list[tuple[Decimal, str]] = []
            for sym in universe:
                tgt_weight = self._target_allocations.get(sym, Decimal("0"))
                if tgt_weight <= Decimal("0"):
                    continue
                price = prices[sym]
                # Incremental fee for adding 1 share (proportional part only if already buying).
                incremental_fee = price * (config.commission_bps / _BPS_DIVISOR)
                if updated[sym] == current_shares_map[sym]:
                    incremental_fee += config.fixed_fee
                if price + incremental_fee <= residual_cash:
                    curr_w = (updated[sym] * price) / investable_value
                    gap = tgt_weight - curr_w
                    candidates.append((gap, sym))

            if not candidates:
                break

            candidates.sort(key=lambda item: (-item[0], item[1]))
            best_gap, best_sym = candidates[0]
            if best_gap <= Decimal("0"):
                break

            price = prices[best_sym]
            incremental_fee = price * (config.commission_bps / _BPS_DIVISOR)
            if updated[best_sym] == current_shares_map[best_sym]:
                incremental_fee += config.fixed_fee
            updated[best_sym] += Decimal("1")
            residual_cash -= price + incremental_fee
            allocated_extra += 1

        if allocated_extra > 0:
            notes.append(
                f"Greedy residual policy allocated {allocated_extra} additional whole share(s)."
            )
        return updated
