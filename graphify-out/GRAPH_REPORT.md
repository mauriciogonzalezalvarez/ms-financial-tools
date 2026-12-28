# Graph Report - ms-financial-tools  (2026-12-27)

## Corpus Check
- 70 files · ~285,932 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: .ipynb 2, .lock 1)

## Summary
- 434 nodes · 1092 edges · 18 communities (12 shown, 6 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 121 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Portfolio Core & Rebalance Demo
- Analytics API & Colab Guardrails
- Market Data Adapters & Parser
- Skills, Docs & Quant Literature
- FastAPI App & Exception Handling
- Config Cascade & Settings
- RP, HRP & Black-Litterman
- Portfolio Metrics & Covariance
- Markowitz Efficient Frontier
- Monte Carlo Simulation Engine
- Historical Backtesting Engine
- Portfolio v1 HTTP Endpoints
- Analytics Unit Test Suite
- Backtest Rebalance Scheduling
- Project Metadata Root

## God Nodes (most connected - your core abstractions)
1. `DomainValidationError` - 48 edges
2. `Portfolio` - 34 edges
3. `Stock` - 28 edges
4. `Settings` - 24 edges
5. `Position` - 22 edges
6. `parse_market_data_bytes()` - 20 edges
7. `RebalanceConfig` - 19 edges
8. `compute_efficient_frontier()` - 18 edges
9. `resolve_market_stats()` - 17 edges
10. `compute_portfolio_metrics()` - 17 edges

## Surprising Connections (you probably didn't know these)
- `test_parse_csv_long()` --calls--> `parse_market_data_bytes()`  [INFERRED]
  tests/unit/test_file_parser.py → src/ms_financial_tools/adapters/market_data/file_parser.py
- `test_parse_csv_wide()` --calls--> `parse_market_data_bytes()`  [INFERRED]
  tests/unit/test_file_parser.py → src/ms_financial_tools/adapters/market_data/file_parser.py
- `_sample_stats()` --calls--> `generate_sample_price_history()`  [INFERRED]
  tests/unit/test_analytics_engines.py → src/ms_financial_tools/adapters/market_data/sample_data.py
- `test_metrics_and_backtest()` --calls--> `BacktestConfig`  [INFERRED]
  tests/unit/test_analytics_engines.py → src/ms_financial_tools/domain/analytics/backtest.py
- `test_metrics_and_backtest()` --calls--> `run_backtest()`  [INFERRED]
  tests/unit/test_analytics_engines.py → src/ms_financial_tools/domain/analytics/backtest.py

## Import Cycles
- None detected.

## Communities (18 total, 6 thin omitted)

### Community 0 - "Portfolio Core & Rebalance Demo"
Cohesion: 0.06
Nodes (19): main(), Position, RebalanceConfig, RebalanceMode, RebalanceResult, ResidualCashPolicy, TradeAction, TradeOrder (+11 more)

### Community 1 - "Analytics API & Colab Guardrails"
Cohesion: 0.08
Nodes (37): build_colab_handoff_hint(), enforce_local_compute_guardrail(), resolve_market_stats(), ResolvedMarketStats, BacktestRequest, BacktestResponse, BlackLittermanRequest, BlackLittermanViewInput (+29 more)

### Community 2 - "Market Data Adapters & Parser"
Cohesion: 0.06
Nodes (14): MarketDataProvider, _df_to_normalized(), _find_col(), _normalize_dataframe(), NormalizedMarketData, parse_market_data_bytes(), generate_sample_price_history(), YFinanceMarketDataProvider (+6 more)

### Community 3 - "Skills, Docs & Quant Literature"
Cohesion: 0.07
Nodes (34): Colab Compute Handoff Skill, Standard JSON Exchange Contract (dates, symbols, prices), HTTP 422 Colab Handoff Response (recommended_runtime, notebook_path, payload), FastAPI Quant Service Skill, HTTP Error Mapping (400 Validation/Parsing, 422 Optimization/ComputeLimit), FastAPI CPU/IO Execution Model (def threadpool vs async def), File Upload Support (wide/long CSV/XLSX/JSON via parse_market_data_bytes), 3-Level Parameter Cascade (YAML/env -> constructor -> request) (+26 more)

### Community 4 - "FastAPI App & Exception Handling"
Cohesion: 0.07
Nodes (6): create_app(), get_active_defaults(), get_sample_data(), parse_uploaded_file(), ComputeLimitExceededError, FinancialToolsError

### Community 5 - "Config Cascade & Settings"
Cohesion: 0.14
Nodes (11): AnalyticsDefaults, AppSettings, BlackLittermanDefaults, ComputeGuardrails, _deep_merge(), EfficientFrontierDefaults, _find_default_yaml_path(), load_yaml_defaults() (+3 more)

### Community 6 - "RP, HRP & Black-Litterman"
Cohesion: 0.18
Nodes (7): BlackLittermanView, _cluster_variance(), _compute_risk_contributions(), OptimizationResult, optimize_black_litterman(), optimize_hrp(), optimize_risk_parity()

### Community 7 - "Portfolio Metrics & Covariance"
Cohesion: 0.12
Nodes (6): compute_portfolio_metrics(), MetricsResult, compute_returns(), cov_to_corr(), estimate_covariance(), estimate_mean_returns()

### Community 8 - "Markowitz Efficient Frontier"
Cohesion: 0.20
Nodes (10): _build_bounds(), compute_efficient_frontier(), EfficientFrontierConfig, EfficientFrontierResult, PortfolioPoint, _solve_max_return(), _solve_max_sharpe(), _solve_min_vol() (+2 more)

### Community 9 - "Monte Carlo Simulation Engine"
Cohesion: 0.20
Nodes (6): MonteCarloConfig, MonteCarloResult, run_monte_carlo(), _simulate_block_bootstrap_paths(), _simulate_gbm_paths(), repair_psd()

### Community 11 - "Portfolio v1 HTTP Endpoints"
Cohesion: 0.29
Nodes (8): RebalanceRequest, RebalanceResponse, TradeOrderResponse, _build_rebalance_config(), _execute_rebalance(), _convert_order(), rebalance_portfolio(), rebalance_portfolio_from_file()

### Community 12 - "Analytics Unit Test Suite"
Cohesion: 0.62
Nodes (5): _sample_stats(), test_efficient_frontier_and_advanced_optimizers(), test_metrics_and_backtest(), test_monte_carlo_gbm_and_block_bootstrap_reproducible(), test_repair_psd_and_covariance_methods()

## Knowledge Gaps
- **14 isolated node(s):** `ms-financial-tools`, `FastAPI CPU/IO Execution Model (def threadpool vs async def)`, `Sharpe (1966 / 1994) - The Sharpe Ratio`, `Maillard, Roncalli & Teiletche (2010) - Equally Weighted Risk Contribution (ERC)`, `Correlated GBM Step via Cholesky Factorization` (+9 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 171 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `DomainValidationError` connect `Portfolio Core & Rebalance Demo` to `Analytics API & Colab Guardrails`, `FastAPI App & Exception Handling`, `RP, HRP & Black-Litterman`, `Portfolio Metrics & Covariance`, `Markowitz Efficient Frontier`, `Monte Carlo Simulation Engine`, `Historical Backtesting Engine`, `Portfolio v1 HTTP Endpoints`?**
  _High betweenness centrality (0.210) - this node is a cross-community bridge._
- **Are the 9 inferred relationships involving `DomainValidationError` (e.g. with `create_app()` and `efficient_frontier_from_file()`) actually correct?**
  _`DomainValidationError` has 9 INFERRED edges - model-reasoned connections that need verification._
- **What connects `ms-financial-tools`, `FastAPI CPU/IO Execution Model (def threadpool vs async def)`, `Sharpe (1966 / 1994) - The Sharpe Ratio` to the rest of the system?**
  _14 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Portfolio Core & Rebalance Demo` be split into smaller, more focused modules?**
  _Cohesion score 0.056687565308254965 - nodes in this community are weakly interconnected._
- **Why does `Portfolio` connect `Portfolio Core & Rebalance Demo` to `Portfolio v1 HTTP Endpoints`?**
  _High betweenness centrality (0.050) - this node is a cross-community bridge._
- **Are the 17 inferred relationships involving `Portfolio` (e.g. with `main()` and `_execute_rebalance()`) actually correct?**
  _`Portfolio` has 17 INFERRED edges - model-reasoned connections that need verification._
- **Should `Analytics API & Colab Guardrails` be split into smaller, more focused modules?**
  _Cohesion score 0.08243727598566308 - nodes in this community are weakly interconnected._