import numpy as np
import pytest

from ms_financial_tools.adapters.market_data import generate_sample_price_history
from ms_financial_tools.domain.analytics import (
    BacktestConfig,
    BlackLittermanView,
    EfficientFrontierConfig,
    MonteCarloConfig,
    compute_efficient_frontier,
    compute_portfolio_metrics,
    compute_returns,
    estimate_covariance,
    estimate_mean_returns,
    optimize_black_litterman,
    optimize_hrp,
    optimize_risk_parity,
    repair_psd,
    run_backtest,
    run_monte_carlo,
)


def _sample_stats():
    prices = generate_sample_price_history(n_days=252, seed=42)
    rets = compute_returns(prices, return_type="simple")
    symbols = list(prices.columns)
    mu = estimate_mean_returns(rets, annualization_factor=252)
    cov = estimate_covariance(rets, method="ledoit_wolf", annualization_factor=252)
    return prices, rets, symbols, mu, cov


def test_repair_psd_and_covariance_methods() -> None:
    bad = np.array([[1.0, 1.5], [1.5, 1.0]])
    fixed = repair_psd(bad, min_eigenvalue=1e-6)
    eigvals = np.linalg.eigvalsh(fixed)
    assert np.all(eigvals >= 1e-6 - 1e-12)

    _, rets, _, _, _ = _sample_stats()
    for method in ("ledoit_wolf", "sample", "ewma"):
        cov = estimate_covariance(rets, method=method)
        assert cov.shape == (4, 4)
        assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_monte_carlo_gbm_and_block_bootstrap_reproducible() -> None:
    _, rets, _, mu, cov = _sample_stats()
    w = np.array([0.25, 0.25, 0.25, 0.25])

    res1 = run_monte_carlo(
        initial_value=10_000.0,
        weights=w,
        mu=mu,
        cov=cov,
        target_value=11_000.0,
        config=MonteCarloConfig(n_simulations=500, horizon_days=60, method="gbm", seed=123),
    )
    res2 = run_monte_carlo(
        initial_value=10_000.0,
        weights=w,
        mu=mu,
        cov=cov,
        target_value=11_000.0,
        config=MonteCarloConfig(n_simulations=500, horizon_days=60, method="gbm", seed=123),
    )
    assert res1.mean_terminal_value == pytest.approx(res2.mean_terminal_value)
    assert res1.cvar_amount >= res1.var_amount >= 0.0
    assert res1.probability_of_target is not None

    boot = run_monte_carlo(
        initial_value=10_000.0,
        weights=w,
        historical_returns=rets.to_numpy(),
        config=MonteCarloConfig(
            n_simulations=400, horizon_days=30, method="block_bootstrap", block_size=10, seed=7
        ),
    )
    assert boot.method == "block_bootstrap"
    assert boot.median_terminal_value > 0


def test_efficient_frontier_and_advanced_optimizers() -> None:
    _, _, symbols, mu, cov = _sample_stats()

    ef = compute_efficient_frontier(
        symbols=symbols,
        mu=mu,
        cov=cov,
        target_return=float(mu.mean()),
        config=EfficientFrontierConfig(n_points=12, risk_free_rate=0.04),
    )
    assert ef.max_sharpe.sharpe_ratio >= ef.min_volatility.sharpe_ratio - 1e-6
    assert sum(ef.max_sharpe.weights.values()) == pytest.approx(1.0, abs=1e-4)
    assert len(ef.frontier_points) >= 5
    assert ef.target_return_portfolio is not None

    rp = optimize_risk_parity(symbols=symbols, cov=cov, mu=mu)
    rc_vals = list(rp.risk_contributions.values())
    assert max(rc_vals) - min(rc_vals) < 0.02

    hrp = optimize_hrp(symbols=symbols, cov=cov, mu=mu)
    assert sum(hrp.weights.values()) == pytest.approx(1.0, abs=1e-6)
    assert len(hrp.metadata["quasi_diagonal_order"]) == len(symbols)

    bl = optimize_black_litterman(
        symbols=symbols,
        cov=cov,
        market_weights=np.full(len(symbols), 0.25),
        views=[
            BlackLittermanView(
                assets={"META": 1.0, "AAPL": -1.0}, expected_return=0.06, confidence=0.7
            ),
            BlackLittermanView(assets={"NVDA": 1.0}, expected_return=0.22),
        ],
    )
    assert sum(bl.weights.values()) == pytest.approx(1.0, abs=1e-4)
    assert bl.metadata["views_count"] == 2


def test_metrics_and_backtest() -> None:
    prices, _, _, _, _ = _sample_stats()
    w = {"META": 0.25, "AAPL": 0.25, "MSFT": 0.25, "NVDA": 0.25}

    m = compute_portfolio_metrics(
        prices=prices,
        weights=w,
        benchmark_prices=prices["AAPL"],
    )
    assert m.max_drawdown <= 0.0
    assert m.beta is not None
    assert m.correlation_matrix["META"]["META"] == pytest.approx(1.0)

    bt = run_backtest(
        prices=prices,
        target_weights=w,
        config=BacktestConfig(
            initial_value=10_000.0, rebalance_frequency="quarterly", commission_bps=5.0
        ),
    )
    assert len(bt.equity_curve) == len(prices)
    assert bt.rebalance_count >= 1
    assert bt.total_fees > 0.0
