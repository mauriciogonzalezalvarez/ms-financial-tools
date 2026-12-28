"""Data normalization, offline sample datasets, and component default inspection."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, Depends, File, Query, UploadFile

from ms_financial_tools.adapters.market_data import (
    SAMPLE_PORTFOLIO_SNAPSHOT,
    generate_sample_price_history,
    parse_market_data_bytes,
)
from ms_financial_tools.api.schemas import NormalizedMarketDataResponse
from ms_financial_tools.config import Settings, get_settings

router = APIRouter(prefix="/v1", tags=["Data & Configuration"])


@router.post(
    "/data/parse-file",
    response_model=NormalizedMarketDataResponse,
    summary="Normalize CSV, XLSX, or JSON price file into standard JSON schema",
)
async def parse_uploaded_file(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> NormalizedMarketDataResponse:
    """Accept wide or long CSV/XLSX/JSON price files and return normalized JSON."""
    raw_bytes = await file.read()
    parsed = parse_market_data_bytes(
        raw_bytes,
        filename=file.filename or "upload.csv",
        max_size_mb=settings.compute_guardrails.max_upload_size_mb,
    )
    return NormalizedMarketDataResponse(**asdict(parsed))


@router.get("/data/sample", summary="Get deterministic offline sample dataset")
def get_sample_data(
    n_days: int = Query(default=252, ge=30, le=1260),
    seed: int = Query(default=42),
) -> dict[str, Any]:
    """Return a reproducible offline dataset ready for Swagger or Colab testing."""
    df = generate_sample_price_history(n_days=n_days, seed=seed)
    return {
        "portfolio": SAMPLE_PORTFOLIO_SNAPSHOT,
        "dates": [d.strftime("%Y-%m-%d") for d in df.index],
        "symbols": list(df.columns),
        "prices": {col: df[col].tolist() for col in df.columns},
    }


@router.get("/config/defaults", summary="Inspect active component defaults (YAML + env)")
def get_active_defaults(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    """Expose effective level-1 defaults and local compute guardrails."""
    return settings.model_dump()
