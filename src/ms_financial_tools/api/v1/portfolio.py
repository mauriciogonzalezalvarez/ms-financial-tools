"""Portfolio management & rebalancing endpoints (/v1/portfolio/*)."""

from __future__ import annotations

import json
from dataclasses import asdict
from decimal import Decimal

from fastapi import APIRouter, Depends, File, Form, UploadFile

from ms_financial_tools.adapters.market_data import parse_market_data_bytes
from ms_financial_tools.api.schemas import (
    RebalanceRequest,
    RebalanceResponse,
    TradeOrderResponse,
)
from ms_financial_tools.config import Settings, get_settings
from ms_financial_tools.domain.portfolio import (
    Portfolio,
    Position,
    RebalanceConfig,
    RebalanceMode,
    ResidualCashPolicy,
    Stock,
)
from ms_financial_tools.exceptions import DomainValidationError

router = APIRouter(prefix="/v1/portfolio", tags=["Portfolio & Rebalance"])


def _build_rebalance_config(req: RebalanceRequest, settings: Settings) -> RebalanceConfig:
    d = settings.rebalance
    p = req.params
    return RebalanceConfig(
        mode=RebalanceMode(p.mode or d.mode),
        residual_cash_policy=ResidualCashPolicy(p.residual_cash_policy or d.residual_cash_policy),
        drift_threshold=Decimal(
            str(p.drift_threshold if p.drift_threshold is not None else d.drift_threshold)
        ),
        min_trade_amount=Decimal(
            str(p.min_trade_amount if p.min_trade_amount is not None else d.min_trade_amount)
        ),
        commission_bps=Decimal(
            str(p.commission_bps if p.commission_bps is not None else d.commission_bps)
        ),
        fixed_fee=Decimal(str(p.fixed_fee if p.fixed_fee is not None else d.fixed_fee)),
        allocation_tolerance=Decimal(
            str(
                p.allocation_tolerance
                if p.allocation_tolerance is not None
                else d.allocation_tolerance
            )
        ),
    )


def _execute_rebalance(req: RebalanceRequest, settings: Settings) -> RebalanceResponse:
    cfg = _build_rebalance_config(req, settings)
    positions: list[Position] = []
    catalog: dict[str, Stock] = {}

    for sym, raw_price in req.latest_prices.items():
        norm = sym.strip().upper()
        catalog[norm] = Stock(norm, raw_price)

    for holding in req.holdings:
        norm = holding.symbol.strip().upper()
        stock = catalog.get(norm) or Stock(norm)
        if holding.current_price is not None:
            stock.current_price(holding.current_price)
        catalog[norm] = stock
        positions.append(Position(stock=stock, shares=holding.shares))

    allocations: dict[Stock | str, Decimal | int | float | str] = {
        sym: weight for sym, weight in req.target_allocations.items()
    }
    portfolio = Portfolio(
        positions=positions,
        allocated_stocks=allocations,
        cash=req.cash,
        default_config=cfg,
        price_catalog=catalog,
    )
    result = portfolio.rebalance(cash_flow=req.cash_flow, config=cfg)

    def _convert_order(order) -> TradeOrderResponse:
        d = asdict(order)
        d["action"] = order.action.value
        for k, v in list(d.items()):
            if isinstance(v, Decimal):
                d[k] = float(v)
        return TradeOrderResponse(**d)

    orders = [_convert_order(o) for o in result.orders]
    buy_orders = [_convert_order(o) for o in result.buy_orders]
    sell_orders = [_convert_order(o) for o in result.sell_orders]

    return RebalanceResponse(
        total_value_before=float(result.total_value_before),
        cash_before=float(result.cash_before),
        cash_flow=float(result.cash_flow),
        investable_value=float(result.investable_value),
        cash_after=float(result.cash_after),
        total_buy_value=float(result.total_buy_value),
        total_sell_value=float(result.total_sell_value),
        total_estimated_fees=float(result.total_estimated_fees),
        mode=result.mode.value,
        residual_cash_policy=result.residual_cash_policy.value,
        orders=orders,
        buy_orders=buy_orders,
        sell_orders=sell_orders,
        skipped_symbols=result.skipped_symbols,
        post_rebalance_weights={k: float(v) for k, v in result.post_rebalance_weights.items()},
        notes=result.notes,
    )


@router.post("/rebalance", response_model=RebalanceResponse, summary="Rebalance a portfolio")
def rebalance_portfolio(
    request: RebalanceRequest,
    settings: Settings = Depends(get_settings),
) -> RebalanceResponse:
    """Compute BUY/SELL/HOLD orders to align holdings with target allocations."""
    return _execute_rebalance(request, settings)


@router.post(
    "/rebalance/from-file",
    response_model=RebalanceResponse,
    summary="Rebalance using latest prices from an uploaded CSV/XLSX/JSON file",
)
async def rebalance_portfolio_from_file(
    file: UploadFile = File(...),
    payload_json: str = Form(..., description="JSON string matching RebalanceRequest."),
    settings: Settings = Depends(get_settings),
) -> RebalanceResponse:
    """Extract latest prices from the uploaded file and run portfolio rebalancing."""
    raw_bytes = await file.read()
    parsed = parse_market_data_bytes(
        raw_bytes,
        filename=file.filename or "upload.csv",
        max_size_mb=settings.compute_guardrails.max_upload_size_mb,
    )
    try:
        req = RebalanceRequest.model_validate(json.loads(payload_json))
    except Exception as exc:
        raise DomainValidationError(f"Invalid payload_json for rebalance: {exc}") from exc

    merged_prices = dict(parsed.latest_prices)
    merged_prices.update(req.latest_prices)
    req.latest_prices = merged_prices
    return _execute_rebalance(req, settings)
