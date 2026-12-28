"""Quantitative analytics endpoints (/v1/analytics/*)."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, File, Form, UploadFile

from ms_financial_tools.adapters.colab import enforce_local_compute_guardrail
from ms_financial_tools.adapters.market_data import parse_market_data_bytes
from ms_financial_tools.api.dependencies import resolve_market_stats
from ms_financial_tools.api.schemas import (
    BacktestRequest,
    BacktestResponse,
    BlackLittermanRequest,
    EfficientFrontierRequest,
    EfficientFrontierResponse,
    HRPRequest,
    MetricsRequest,
    MetricsResponse,
    MonteCarloRequest,
    MonteCarloResponse,
    OptimizationResponse,
    RiskParityRequest,
)
from ms_financial_tools.config import Settings, get_settings
from ms_financial_tools.domain.analytics import (
    BacktestConfig,
    BlackLittermanView,
    EfficientFrontierConfig,
    MonteCarloConfig,
    compute_efficient_frontier,
    compute_portfolio_metrics,
    ensure_price_dataframe,
    optimize_black_litterman,
    optimize_hrp,
    optimize_risk_parity,
    run_backtest,
    run_monte_carlo,
)
from ms_financial_tools.exceptions import DomainValidationError

router = APIRouter(prefix="/v1/analytics", tags=["Quantitative Analytics"])


@router.post(
    "/monte-carlo",
    response_model=MonteCarloResponse,
    summary="Run Monte Carlo portfolio simulation (GBM or block bootstrap)",
)
def monte_carlo_endpoint(
    request: MonteCarloRequest,
    settings: Settings = Depends(get_settings),
) -> MonteCarloResponse:
    mc_defaults = settings.monte_carlo
    guard = settings.compute_guardrails
    n_sims = request.n_simulations or mc_defaults.default_simulations
    method = request.method or mc_defaults.default_method

    enforce_local_compute_guardrail(
        operation="monte_carlo",
        metric="n_simulations",
        requested=n_sims,
        limit=guard.max_simulations_local,
        allow_heavy_local=request.allow_heavy_local or guard.allow_heavy_local_default,
        payload=request.model_dump(exclude_none=True),
    )

    stats = resolve_market_stats(request, settings, require_mu=(method == "gbm"))
    enforce_local_compute_guardrail(
        operation="monte_carlo",
        metric="n_assets",
        requested=len(stats.symbols),
        limit=guard.max_assets_local,
        allow_heavy_local=request.allow_heavy_local or guard.allow_heavy_local_default,
        payload=request.model_dump(exclude_none=True),
    )

    weights = np.array([float(request.weights.get(s, 0.0)) for s in stats.symbols], dtype=float)
    cfg = MonteCarloConfig(
        n_simulations=n_sims,
        horizon_days=request.horizon_days or mc_defaults.default_horizon_days,
        annualization_factor=request.annualization_factor
        or settings.analytics.annualization_factor,
        method=method,
        block_size=request.block_size or mc_defaults.default_block_size,
        percentiles=request.percentiles or list(mc_defaults.default_percentiles),
        confidence_level=request.confidence_level or mc_defaults.default_confidence_level,
        seed=request.seed,
        max_sample_paths=request.max_sample_paths,
    )
    hist_arr = stats.returns_df.to_numpy(dtype=float) if stats.returns_df is not None else None
    result = run_monte_carlo(
        initial_value=request.initial_value,
        weights=weights,
        mu=stats.mu,
        cov=stats.cov,
        historical_returns=hist_arr,
        target_value=request.target_value,
        config=cfg,
    )
    return MonteCarloResponse(**asdict(result))


def _run_ef(request: EfficientFrontierRequest, settings: Settings) -> EfficientFrontierResponse:
    guard = settings.compute_guardrails
    n_points = request.n_points or settings.efficient_frontier.default_points
    enforce_local_compute_guardrail(
        operation="efficient_frontier",
        metric="n_points",
        requested=n_points,
        limit=guard.max_frontier_points_local,
        allow_heavy_local=request.allow_heavy_local or guard.allow_heavy_local_default,
        payload=request.model_dump(exclude_none=True),
    )

    stats = resolve_market_stats(request, settings, require_mu=True)
    enforce_local_compute_guardrail(
        operation="efficient_frontier",
        metric="n_assets",
        requested=len(stats.symbols),
        limit=guard.max_assets_local,
        allow_heavy_local=request.allow_heavy_local or guard.allow_heavy_local_default,
        payload=request.model_dump(exclude_none=True),
    )
    assert stats.mu is not None

    cfg = EfficientFrontierConfig(
        risk_free_rate=(
            request.risk_free_rate
            if request.risk_free_rate is not None
            else settings.analytics.risk_free_rate
        ),
        min_weight=(
            request.min_weight
            if request.min_weight is not None
            else settings.analytics.default_min_weight
        ),
        max_weight=(
            request.max_weight
            if request.max_weight is not None
            else settings.analytics.default_max_weight
        ),
        allow_short=(
            request.allow_short
            if request.allow_short is not None
            else settings.analytics.allow_short
        ),
        n_points=n_points,
    )
    result = compute_efficient_frontier(
        symbols=stats.symbols,
        mu=stats.mu,
        cov=stats.cov,
        target_return=request.target_return,
        target_risk=request.target_risk,
        config=cfg,
    )
    return EfficientFrontierResponse(**asdict(result))


@router.post(
    "/efficient-frontier",
    response_model=EfficientFrontierResponse,
    summary="Compute Markowitz efficient frontier",
)
def efficient_frontier_endpoint(
    request: EfficientFrontierRequest,
    settings: Settings = Depends(get_settings),
) -> EfficientFrontierResponse:
    return _run_ef(request, settings)


@router.post(
    "/efficient-frontier/from-file",
    response_model=EfficientFrontierResponse,
    summary="Compute Markowitz efficient frontier from uploaded CSV/XLSX/JSON",
)
async def efficient_frontier_from_file(
    file: UploadFile = File(...),
    payload_json: str = Form(default="{}", description="Optional EfficientFrontierRequest params."),
    settings: Settings = Depends(get_settings),
) -> EfficientFrontierResponse:
    raw_bytes = await file.read()
    parsed = parse_market_data_bytes(
        raw_bytes,
        filename=file.filename or "upload.csv",
        max_size_mb=settings.compute_guardrails.max_upload_size_mb,
    )
    try:
        extra = json.loads(payload_json) if payload_json.strip() else {}
        req = EfficientFrontierRequest.model_validate(
            {**extra, "prices": parsed.prices, "dates": parsed.dates}
        )
    except Exception as exc:
        raise DomainValidationError(f"Invalid payload_json: {exc}") from exc
    return _run_ef(req, settings)


@router.post(
    "/optimize/risk-parity",
    response_model=OptimizationResponse,
    summary="Optimize Equal Risk Contribution (Risk Parity) portfolio",
)
def risk_parity_endpoint(
    request: RiskParityRequest,
    settings: Settings = Depends(get_settings),
) -> OptimizationResponse:
    stats = resolve_market_stats(request, settings, require_mu=False)
    enforce_local_compute_guardrail(
        operation="optimization",
        metric="n_assets",
        requested=len(stats.symbols),
        limit=settings.compute_guardrails.max_assets_local,
        allow_heavy_local=request.allow_heavy_local
        or settings.compute_guardrails.allow_heavy_local_default,
        payload=request.model_dump(exclude_none=True),
    )
    rf = (
        request.risk_free_rate
        if request.risk_free_rate is not None
        else settings.analytics.risk_free_rate
    )
    result = optimize_risk_parity(
        symbols=stats.symbols,
        cov=stats.cov,
        mu=stats.mu,
        risk_free_rate=rf,
        risk_budget=request.risk_budget,
    )
    return OptimizationResponse(**asdict(result))


@router.post(
    "/optimize/hrp",
    response_model=OptimizationResponse,
    summary="Optimize Hierarchical Risk Parity (HRP) portfolio",
)
def hrp_endpoint(
    request: HRPRequest,
    settings: Settings = Depends(get_settings),
) -> OptimizationResponse:
    stats = resolve_market_stats(request, settings, require_mu=False)
    enforce_local_compute_guardrail(
        operation="optimization",
        metric="n_assets",
        requested=len(stats.symbols),
        limit=settings.compute_guardrails.max_assets_local,
        allow_heavy_local=request.allow_heavy_local
        or settings.compute_guardrails.allow_heavy_local_default,
        payload=request.model_dump(exclude_none=True),
    )
    rf = (
        request.risk_free_rate
        if request.risk_free_rate is not None
        else settings.analytics.risk_free_rate
    )
    result = optimize_hrp(
        symbols=stats.symbols,
        cov=stats.cov,
        mu=stats.mu,
        risk_free_rate=rf,
        linkage_method=request.linkage_method,
    )
    return OptimizationResponse(**asdict(result))


@router.post(
    "/optimize/black-litterman",
    response_model=OptimizationResponse,
    summary="Optimize Black-Litterman portfolio with absolute/relative views",
)
def black_litterman_endpoint(
    request: BlackLittermanRequest,
    settings: Settings = Depends(get_settings),
) -> OptimizationResponse:
    stats = resolve_market_stats(request, settings, require_mu=False)
    enforce_local_compute_guardrail(
        operation="optimization",
        metric="n_assets",
        requested=len(stats.symbols),
        limit=settings.compute_guardrails.max_assets_local,
        allow_heavy_local=request.allow_heavy_local
        or settings.compute_guardrails.allow_heavy_local_default,
        payload=request.model_dump(exclude_none=True),
    )
    w_mkt = np.array(
        [float(request.market_weights.get(s, 0.0)) for s in stats.symbols], dtype=float
    )
    views = [
        BlackLittermanView(
            assets=v.assets,
            expected_return=v.expected_return,
            confidence=v.confidence,
        )
        for v in request.views
    ]
    result = optimize_black_litterman(
        symbols=stats.symbols,
        cov=stats.cov,
        market_weights=w_mkt,
        views=views,
        tau=request.tau if request.tau is not None else settings.black_litterman.default_tau,
        risk_aversion=(
            request.risk_aversion
            if request.risk_aversion is not None
            else settings.black_litterman.default_risk_aversion
        ),
        risk_free_rate=(
            request.risk_free_rate
            if request.risk_free_rate is not None
            else settings.analytics.risk_free_rate
        ),
        allow_short=(
            request.allow_short
            if request.allow_short is not None
            else settings.analytics.allow_short
        ),
        min_weight=(
            request.min_weight
            if request.min_weight is not None
            else settings.analytics.default_min_weight
        ),
        max_weight=(
            request.max_weight
            if request.max_weight is not None
            else settings.analytics.default_max_weight
        ),
    )
    return OptimizationResponse(**asdict(result))


@router.post(
    "/metrics",
    response_model=MetricsResponse,
    summary="Compute risk-adjusted performance metrics and correlation/covariance matrices",
)
def metrics_endpoint(
    request: MetricsRequest,
    settings: Settings = Depends(get_settings),
) -> MetricsResponse:
    df = ensure_price_dataframe(request.prices, dates=request.dates)
    bm = pd.Series(request.benchmark_prices, index=df.index) if request.benchmark_prices else None
    result = compute_portfolio_metrics(
        prices=df,
        weights=request.weights,
        benchmark_prices=bm,
        annualization_factor=request.annualization_factor
        or settings.analytics.annualization_factor,
        risk_free_rate=(
            request.risk_free_rate
            if request.risk_free_rate is not None
            else settings.analytics.risk_free_rate
        ),
        covariance_method=request.covariance_method or settings.analytics.covariance_method,
    )
    return MetricsResponse(**asdict(result))


@router.post(
    "/backtest",
    response_model=BacktestResponse,
    summary="Run historical portfolio backtest with configurable rebalance schedule",
)
def backtest_endpoint(
    request: BacktestRequest,
    settings: Settings = Depends(get_settings),
) -> BacktestResponse:
    df = ensure_price_dataframe(request.prices, dates=request.dates)
    cfg = BacktestConfig(
        initial_value=request.initial_value,
        rebalance_frequency=request.rebalance_frequency,
        drift_threshold=request.drift_threshold,
        commission_bps=request.commission_bps,
        annualization_factor=request.annualization_factor
        or settings.analytics.annualization_factor,
        risk_free_rate=(
            request.risk_free_rate
            if request.risk_free_rate is not None
            else settings.analytics.risk_free_rate
        ),
    )
    result = run_backtest(prices=df, target_weights=request.target_weights, config=cfg)
    return BacktestResponse(**asdict(result))
