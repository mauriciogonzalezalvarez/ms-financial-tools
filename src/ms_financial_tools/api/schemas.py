"""Pydantic v2 schemas for ms-financial-tools REST API v1."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorResponse(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class HoldingInput(BaseModel):
    symbol: str = Field(..., min_length=1, examples=["META"])
    shares: Decimal = Field(..., ge=0, examples=[10])
    current_price: Decimal | None = Field(default=None, gt=0, examples=[580.0])


class RebalanceParams(BaseModel):
    mode: Literal["fractional", "whole_shares"] | None = None
    residual_cash_policy: Literal["keep_cash", "greedy_allocate"] | None = None
    drift_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    min_trade_amount: float | None = Field(default=None, ge=0.0)
    commission_bps: float | None = Field(default=None, ge=0.0)
    fixed_fee: float | None = Field(default=None, ge=0.0)
    allocation_tolerance: float | None = Field(default=None, gt=0.0, le=1e-2)


class RebalanceRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "holdings": [
                    {"symbol": "META", "shares": 10, "current_price": 580.0},
                    {"symbol": "AAPL", "shares": 15, "current_price": 230.0},
                    {"symbol": "MSFT", "shares": 2, "current_price": 420.0},
                ],
                "target_allocations": {"META": 0.40, "AAPL": 0.60},
                "latest_prices": {"META": 580.0, "AAPL": 230.0, "MSFT": 420.0},
                "cash": 500.0,
                "cash_flow": 0.0,
                "params": {"mode": "fractional", "drift_threshold": 0.0},
            }
        }
    )

    holdings: list[HoldingInput] = Field(default_factory=list)
    target_allocations: dict[str, float]
    latest_prices: dict[str, float] = Field(default_factory=dict)
    cash: Decimal = Field(default=Decimal("0"), ge=0)
    cash_flow: Decimal = Field(default=Decimal("0"))
    params: RebalanceParams = Field(default_factory=RebalanceParams)


class TradeOrderResponse(BaseModel):
    symbol: str
    action: Literal["BUY", "SELL", "HOLD"]
    price: float
    current_shares: float
    target_shares: float
    delta_shares: float
    current_value: float
    target_value: float
    trade_value: float
    current_weight: float
    target_weight: float
    weight_drift: float
    estimated_fee: float
    reason: str


class RebalanceResponse(BaseModel):
    total_value_before: float
    cash_before: float
    cash_flow: float
    investable_value: float
    cash_after: float
    total_buy_value: float
    total_sell_value: float
    total_estimated_fees: float
    mode: str
    residual_cash_policy: str
    orders: list[TradeOrderResponse]
    buy_orders: list[TradeOrderResponse]
    sell_orders: list[TradeOrderResponse]
    skipped_symbols: list[str]
    post_rebalance_weights: dict[str, float]
    notes: list[str]


class MarketInput(BaseModel):
    """Shared quantitative input: either historical ``prices`` OR direct ``(symbols, mu, cov)``."""

    prices: dict[str, list[float]] | None = None
    dates: list[str] | None = None
    symbols: list[str] | None = None
    mu: list[float] | None = None
    cov: list[list[float]] | None = None
    return_type: Literal["simple", "log"] | None = None
    covariance_method: Literal["ledoit_wolf", "sample", "ewma"] | None = None
    ewma_lambda: float | None = Field(default=None, gt=0.0, lt=1.0)
    annualization_factor: int | None = Field(default=None, ge=1)


class MonteCarloRequest(MarketInput):
    initial_value: float = Field(default=10_000.0, gt=0)
    weights: dict[str, float]
    target_value: float | None = Field(default=None, gt=0)
    n_simulations: int | None = Field(default=None, ge=100)
    horizon_days: int | None = Field(default=None, ge=1)
    method: Literal["gbm", "block_bootstrap"] | None = None
    block_size: int | None = Field(default=None, ge=1)
    percentiles: list[int] | None = None
    confidence_level: float | None = Field(default=None, gt=0.5, lt=1.0)
    seed: int | None = 42
    max_sample_paths: int = Field(default=10, ge=0, le=50)
    allow_heavy_local: bool = False


class MonteCarloResponse(BaseModel):
    method: str
    n_simulations: int
    horizon_days: int
    initial_value: float
    mean_terminal_value: float
    median_terminal_value: float
    std_terminal_value: float
    min_terminal_value: float
    max_terminal_value: float
    percentiles: dict[str, float]
    var_amount: float
    cvar_amount: float
    var_pct: float
    cvar_pct: float
    confidence_level: float
    probability_of_loss: float
    target_value: float | None
    probability_of_target: float | None
    percentile_paths: dict[str, list[float]]
    sample_paths: list[list[float]]
    seed: int | None


class EfficientFrontierRequest(MarketInput):
    risk_free_rate: float | None = None
    min_weight: float | None = Field(default=None, ge=-1.0, le=1.0)
    max_weight: float | None = Field(default=None, gt=0.0, le=2.0)
    allow_short: bool | None = None
    n_points: int | None = Field(default=None, ge=5)
    target_return: float | None = None
    target_risk: float | None = Field(default=None, gt=0.0)
    allow_heavy_local: bool = False


class PortfolioPointResponse(BaseModel):
    weights: dict[str, float]
    expected_return: float
    volatility: float
    sharpe_ratio: float


class EfficientFrontierResponse(BaseModel):
    min_volatility: PortfolioPointResponse
    max_sharpe: PortfolioPointResponse
    frontier_points: list[PortfolioPointResponse]
    target_return_portfolio: PortfolioPointResponse | None = None
    target_risk_portfolio: PortfolioPointResponse | None = None


class RiskParityRequest(MarketInput):
    risk_free_rate: float | None = None
    risk_budget: dict[str, float] | None = None
    allow_heavy_local: bool = False


class HRPRequest(MarketInput):
    risk_free_rate: float | None = None
    linkage_method: Literal["single", "complete", "average", "ward"] = "single"
    allow_heavy_local: bool = False


class BlackLittermanViewInput(BaseModel):
    assets: dict[str, float] = Field(..., examples=[{"META": 1.0, "AAPL": -1.0}])
    expected_return: float = Field(..., examples=[0.04])
    confidence: float | None = Field(default=None, gt=0.0, lt=1.0, examples=[0.65])


class BlackLittermanRequest(MarketInput):
    market_weights: dict[str, float]
    views: list[BlackLittermanViewInput] = Field(default_factory=list)
    tau: float | None = Field(default=None, gt=0.0, le=1.0)
    risk_aversion: float | None = Field(default=None, gt=0.0)
    risk_free_rate: float | None = None
    allow_short: bool | None = None
    min_weight: float | None = Field(default=None, ge=-1.0, le=1.0)
    max_weight: float | None = Field(default=None, gt=0.0, le=2.0)
    allow_heavy_local: bool = False


class OptimizationResponse(BaseModel):
    method: str
    weights: dict[str, float]
    expected_return: float | None
    volatility: float
    sharpe_ratio: float | None
    risk_contributions: dict[str, float]
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetricsRequest(BaseModel):
    prices: dict[str, list[float]]
    dates: list[str] | None = None
    weights: dict[str, float]
    benchmark_prices: list[float] | None = None
    risk_free_rate: float | None = None
    covariance_method: Literal["ledoit_wolf", "sample", "ewma"] | None = None
    annualization_factor: int | None = Field(default=None, ge=1)


class MetricsResponse(BaseModel):
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    var_95_daily: float
    cvar_95_daily: float
    beta: float | None
    alpha: float | None
    correlation_matrix: dict[str, dict[str, float]]
    covariance_matrix: dict[str, dict[str, float]]


class BacktestRequest(BaseModel):
    prices: dict[str, list[float]]
    dates: list[str] | None = None
    target_weights: dict[str, float]
    initial_value: float = Field(default=10_000.0, gt=0)
    rebalance_frequency: Literal["none", "monthly", "quarterly", "yearly", "threshold"] = (
        "quarterly"
    )
    drift_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    commission_bps: float = Field(default=0.0, ge=0.0)
    annualization_factor: int | None = Field(default=None, ge=1)
    risk_free_rate: float | None = None


class BacktestResponse(BaseModel):
    dates: list[str]
    equity_curve: list[float]
    final_value: float
    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    rebalance_count: int
    total_turnover: float
    total_fees: float
    final_weights: dict[str, float]


class NormalizedMarketDataResponse(BaseModel):
    source_filename: str
    detected_format: str
    dates: list[str]
    symbols: list[str]
    prices: dict[str, list[float]]
    latest_prices: dict[str, float]
    row_count: int
