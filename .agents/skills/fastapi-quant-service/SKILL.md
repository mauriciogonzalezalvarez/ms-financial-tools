---
name: fastapi-quant-service
description: Engineering standards for building stateless FastAPI + Pydantic v2 quantitative endpoints in ms-financial-tools with hexagonal separation, 3-level parameter cascades, and safe CPU/IO execution.
---

# FastAPI Quant Service Skill

Use this skill when adding or modifying HTTP endpoints under `src/ms_financial_tools/api/` or adapters under `src/ms_financial_tools/adapters/`.

## Architectural Rules
1. **Strict Hexagonal Dependency Direction**:
   - `domain/` must never import `fastapi`, `starlette`, `pydantic_settings`, or `yfinance`.
   - `api/` translates HTTP payloads and uploaded files into domain objects and back.
   - `adapters/` handle external formats (`CSV`/`XLSX`/`JSON`), optional `yfinance`, and Google Colab handoff hints.
2. **100% Stateless Contract**:
   - Do not introduce local SQLite/DB state into endpoints; every call must be self-contained.
3. **3-Level Parameter Cascade**:
   - Level 1: `config/financial_defaults.yaml` + `MS_FIN_*` env vars (`pydantic-settings`).
   - Level 2: Python constructor overrides (`Portfolio(default_config=...)`).
   - Level 3: Per-request payload overrides.
4. **Execution Model**:
   - Use plain `def` for CPU-bound numerical routes (`monte-carlo`, `efficient-frontier`, `optimize/*`, `metrics`, `backtest`) so FastAPI runs them in the worker threadpool.
   - Use `async def` only for routes that perform non-blocking I/O such as `await file.read()`.
5. **Error Mapping**:
   - `DomainValidationError` / `DataParsingError` → HTTP `400` with `{code, message, details}`.
   - `OptimizationError` → HTTP `422`.
   - `ComputeLimitExceededError` → HTTP `422` including `details.colab_handoff_hint`.
6. **File Uploads**:
   - Enforce `max_upload_size_mb` and support both *wide* (`date, META, AAPL`) and *long* (`date, symbol, price`) layouts through `parse_market_data_bytes`.

## Companion Installed Skills
- `managing-python-dependencies`: always manage packages with `uv` (`uv add` / `uv sync`).
- `archify`: generate validated interactive HTML diagrams from repository architecture and flows.
