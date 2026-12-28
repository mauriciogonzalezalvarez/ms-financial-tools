"""Quantitative analytics engines (decoupled from FastAPI and I/O)."""

from ms_financial_tools.domain.analytics.backtest import (
    BacktestConfig,
    BacktestResult,
    run_backtest,
)
from ms_financial_tools.domain.analytics.efficient_frontier import (
    EfficientFrontierConfig,
    EfficientFrontierResult,
    PortfolioPoint,
    compute_efficient_frontier,
)
from ms_financial_tools.domain.analytics.metrics import (
    MetricsResult,
    compute_max_drawdown,
    compute_portfolio_metrics,
)
from ms_financial_tools.domain.analytics.monte_carlo import (
    MonteCarloConfig,
    MonteCarloResult,
    run_monte_carlo,
)
from ms_financial_tools.domain.analytics.optimization import (
    BlackLittermanView,
    OptimizationResult,
    optimize_black_litterman,
    optimize_hrp,
    optimize_risk_parity,
)
from ms_financial_tools.domain.analytics.statistics import (
    compute_returns,
    cov_to_corr,
    ensure_price_dataframe,
    estimate_covariance,
    estimate_mean_returns,
    repair_psd,
)

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "BlackLittermanView",
    "EfficientFrontierConfig",
    "EfficientFrontierResult",
    "MetricsResult",
    "MonteCarloConfig",
    "MonteCarloResult",
    "OptimizationResult",
    "PortfolioPoint",
    "compute_efficient_frontier",
    "compute_max_drawdown",
    "compute_portfolio_metrics",
    "compute_returns",
    "cov_to_corr",
    "ensure_price_dataframe",
    "estimate_covariance",
    "estimate_mean_returns",
    "optimize_black_litterman",
    "optimize_hrp",
    "optimize_risk_parity",
    "repair_psd",
    "run_backtest",
    "run_monte_carlo",
]
