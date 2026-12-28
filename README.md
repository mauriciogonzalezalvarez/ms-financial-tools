# ms-financial-tools

Microservicio **stateless** de gestión de carteras, rebalanceo y análisis financiero cuantitativo construido en **Python 3.12 + FastAPI + NumPy/SciPy**, con arquitectura agnóstica del framework pensada para correr en **local** y delegar cómputo intensivo a **Google Colab**.

## Características principales

- **Módulo Core de Cartera (`domain/portfolio`)**: Implementación documentada de `Stock` (con método `current_price(last_price)`), `Portfolio` y `rebalance()` en precisión `Decimal`, soportando:
  - Ventas de activos fuera del target y compras de activos nuevos.
  - Modos `fractional` y `whole_shares` con política de caja residual (`keep_cash` | `greedy_allocate`).
  - Flujos de caja (`cash_flow`), `drift_threshold`, `min_trade_amount` y comisiones opcionales (`commission_bps`, `fixed_fee`).
- **Motores Cuantitativos Independientes (`domain/analytics`)**:
  - **Estadística de mercado**: retornos simples/log, covarianza `ledoit_wolf` (default), `sample` y `ewma` con reparación PSD.
  - **Simulación de Monte Carlo**: GBM multivariado (Cholesky) y bootstrap histórico por bloques, percentiles, probabilidad de meta, VaR y CVaR.
  - **Frontera Eficiente de Markowitz**: Min Volatility, Max Sharpe, Target Return, Target Risk y curva completa.
  - **Optimización Avanzada**: Risk Parity (ERC), Hierarchical Risk Parity (HRP — López de Prado 2016) y Black-Litterman (He & Litterman + Idzorek).
  - **Métricas y Backtesting**: Sharpe, Sortino, Calmar, Max Drawdown, CAGR, Beta/Alpha y backtesting con rebalanceo configurable.
- **API REST Stateless (`/v1/*`)**: Payloads JSON autosuficientes, carga de archivos **CSV / XLSX / JSON** (`multipart/form-data` y `/v1/data/parse-file`), y guardrails de cómputo local que devuelven HTTP `422` con payload listo para **Google Colab**.
- **Parametría en cascada de 3 niveles**: `config/financial_defaults.yaml` + variables `MS_FIN_*` → constructor del componente → request HTTP.

## Inicio rápido (Local)

```powershell
# 1. Instalar dependencias (entorno gestionado con uv)
uv sync --python 3.12 --extra dev

# 2. Opcional: soporte de descarga de datos reales con yfinance
uv sync --python 3.12 --extra dev --extra market-data

# 3. Ejecutar demo standalone del ejercicio de rebalanceo
uv run python examples/rebalance_demo.py

# 4. Levantar la API local con Swagger/OpenAPI
uv run uvicorn ms_financial_tools.api.main:app --reload
```

- Documentación interactiva (Swagger UI): `http://127.0.0.1:8000/docs`
- Guía para probar cada endpoint (PowerShell / `curl.exe`): [docs/API_TESTING.md](docs/API_TESTING.md)
- Documentación arquitectónica y diagramas: [docs/README.md](docs/README.md)
- ADR Local vs Google Colab: [docs/adr/0001-local-vs-google-colab.md](docs/adr/0001-local-vs-google-colab.md)
- Notebooks para Google Colab: `notebooks/colab/`

## Calidad y pruebas

```powershell
uv run pytest
uv run ruff check src tests
uv run mypy src
```
