"""Configuration management implementing the 3-level parameter cascade.

Precedence (lowest -> highest):
    1. Component defaults loaded from ``config/financial_defaults.yaml`` and
       overridden by ``MS_FIN_*`` environment variables.
    2. Component instance overrides passed to constructors in Python.
    3. Request-level overrides provided in HTTP request payloads.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseModel):
    name: str = "ms-financial-tools"
    version: str = "0.1.0"
    environment: str = "local"
    log_level: str = "INFO"


class RebalanceDefaults(BaseModel):
    mode: Literal["fractional", "whole_shares"] = "fractional"
    residual_cash_policy: Literal["keep_cash", "greedy_allocate"] = "keep_cash"
    drift_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    min_trade_amount: float = Field(default=0.0, ge=0.0)
    commission_bps: float = Field(default=0.0, ge=0.0)
    fixed_fee: float = Field(default=0.0, ge=0.0)
    allocation_tolerance: float = Field(default=1e-4, gt=0.0, le=1e-2)


class AnalyticsDefaults(BaseModel):
    annualization_factor: int = Field(default=252, ge=1)
    risk_free_rate: float = Field(default=0.04, ge=-0.2, le=1.0)
    return_type: Literal["simple", "log"] = "simple"
    covariance_method: Literal["ledoit_wolf", "sample", "ewma"] = "ledoit_wolf"
    ewma_lambda: float = Field(default=0.94, gt=0.0, lt=1.0)
    psd_min_eigenvalue: float = Field(default=1e-8, gt=0.0)
    default_min_weight: float = Field(default=0.0, ge=-1.0, le=1.0)
    default_max_weight: float = Field(default=1.0, gt=0.0, le=2.0)
    allow_short: bool = False


class MonteCarloDefaults(BaseModel):
    default_simulations: int = Field(default=5000, ge=100)
    default_horizon_days: int = Field(default=252, ge=1)
    default_method: Literal["gbm", "block_bootstrap"] = "gbm"
    default_block_size: int = Field(default=20, ge=1)
    default_percentiles: list[int] = Field(default_factory=lambda: [5, 25, 50, 75, 95])
    default_confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)


class EfficientFrontierDefaults(BaseModel):
    default_points: int = Field(default=25, ge=5)


class BlackLittermanDefaults(BaseModel):
    default_tau: float = Field(default=0.05, gt=0.0, le=1.0)
    default_risk_aversion: float = Field(default=2.5, gt=0.0)


class ComputeGuardrails(BaseModel):
    max_simulations_local: int = Field(default=50_000, ge=100)
    max_assets_local: int = Field(default=50, ge=2)
    max_frontier_points_local: int = Field(default=200, ge=5)
    max_upload_size_mb: int = Field(default=10, ge=1)
    allow_heavy_local_default: bool = False


class MarketDataDefaults(BaseModel):
    cache_dir: str = ".cache/market_data"
    cache_ttl_seconds: int = Field(default=3600, ge=0)


class Settings(BaseSettings):
    """Typed application settings loaded from YAML and ``MS_FIN_*`` env vars."""

    model_config = SettingsConfigDict(
        env_prefix="MS_FIN_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app: AppSettings = Field(default_factory=AppSettings)
    rebalance: RebalanceDefaults = Field(default_factory=RebalanceDefaults)
    analytics: AnalyticsDefaults = Field(default_factory=AnalyticsDefaults)
    monte_carlo: MonteCarloDefaults = Field(default_factory=MonteCarloDefaults)
    efficient_frontier: EfficientFrontierDefaults = Field(default_factory=EfficientFrontierDefaults)
    black_litterman: BlackLittermanDefaults = Field(default_factory=BlackLittermanDefaults)
    compute_guardrails: ComputeGuardrails = Field(default_factory=ComputeGuardrails)
    market_data: MarketDataDefaults = Field(default_factory=MarketDataDefaults)


def _find_default_yaml_path() -> Path | None:
    """Locate ``config/financial_defaults.yaml`` relative to cwd or package root."""
    candidates = [
        Path.cwd() / "config" / "financial_defaults.yaml",
        Path(__file__).resolve().parents[2] / "config" / "financial_defaults.yaml",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_yaml_defaults(path: Path | str | None = None) -> dict[str, Any]:
    """Read YAML default configuration into a plain dictionary."""
    target = Path(path) if path is not None else _find_default_yaml_path()
    if target is None or not target.is_file():
        return {}
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@lru_cache(maxsize=1)
def get_settings(config_path: str | None = None) -> Settings:
    """Return cached settings combining YAML defaults with environment overrides."""
    yaml_data = load_yaml_defaults(config_path)
    # Build env-driven overrides only for fields explicitly supplied via env vars.
    env_settings = Settings()
    env_only = env_settings.model_dump(exclude_unset=True)
    merged = _deep_merge(yaml_data, env_only)
    return Settings.model_validate(merged)
