# Documentación Arquitectónica — `ms-financial-tools`

Esta documentación describe la arquitectura modular, el flujo de rebalanceo y parametría en cascada, los estados de un job de cómputo y la estrategia de derivación a **Google Colab**.

> **Nota sobre visualización de diagramas:** Si tu preview de Markdown no renderiza bloques `mermaid` (por ejemplo, sin la extensión *Markdown Preview Mermaid Support*), puedes abrir directamente las versiones **HTML interactivas** (generadas con `archify`) que aparecen en cada sección.

## 1. Diagrama de Componentes

Ver versión interactiva: [system-architecture.html](diagrams/system-architecture.html)

```mermaid
flowchart LR
    Client["Cliente / Swagger UI"] --> API["FastAPI REST API v1"]
    API --> Guard["Compute Guardrails y Config"]
    API --> Parser["File Parser CSV XLSX JSON"]
    API --> Portfolio["portfolio: Stock, Portfolio, rebalance"]
    API --> Stats["analytics: statistics.py"]
    API --> MC["analytics: monte_carlo.py"]
    API --> EF["analytics: efficient_frontier.py"]
    API --> Opt["analytics: RP, HRP, Black-Litterman"]
    API --> Metrics["analytics: metrics.py y backtest.py"]
    Guard -.->|HTTP 422 + colab_handoff_hint| Colab["Google Colab Notebooks"]
    Parser --> Stats
    OptData["yfinance Adapter opcional"] --> Stats
```

## 2. Flujo de Rebalanceo (`Portfolio.rebalance`)

Ver versión interactiva: [rebalance-workflow.html](diagrams/rebalance-workflow.html)

```mermaid
flowchart TD
    A["Inicio: holdings + target_allocations + cash_flow"] --> B["Actualizar precios con Stock.current_price"]
    B --> C["Universo U = holdings union target_allocations"]
    C --> D["Calcular V = suma de posiciones + cash + cash_flow"]
    D --> E{"V > 0?"}
    E -->|No| Z["Retornar sin ordenes"]
    E -->|Si| F["Calcular drift = target_weight - current_weight"]
    F --> G{"Fuera de target?"}
    G -->|Si| H["Orden SELL total"]
    G -->|No| I{"abs(drift) < drift_threshold?"}
    I -->|Si| J["HOLD skipped_symbols"]
    I -->|No| K{"mode == whole_shares?"}
    K -->|Si| L["floor target_shares"]
    K -->|No| M["Cuantizar a share_precision"]
    L --> N{"trade_value < min_trade_amount?"}
    M --> N
    N -->|Si| J
    N -->|No| O["Generar BUY, SELL o HOLD"]
    O --> P{"whole_shares y greedy_allocate?"}
    P -->|Si| Q["Asignar caja residual al mayor deficit"]
    P -->|No| R["Mantener caja residual keep_cash"]
    Q --> S["Estimar comisiones y pesos post-rebalanceo"]
    R --> S
```

## 3. Diagrama de Estados — Ejecución y Handoff a Colab

Ver versión interactiva: [compute-lifecycle.html](diagrams/compute-lifecycle.html)

```mermaid
stateDiagram-v2
    [*] --> Received: Request HTTP v1
    Received --> Validated: Pydantic v2 y Config Cascade
    Received --> Rejected400: Error de dominio o archivo invalido

    Validated --> GuardrailCheck: Verificar limites locales
    GuardrailCheck --> ColabHint422: Excede limite sin allow_heavy_local
    GuardrailCheck --> ComputingLocal: Dentro de limite o allow_heavy_local true

    ComputingLocal --> Succeeded200: Resultado calculado
    ComputingLocal --> SolverError422: Falla de convergencia

    ColabHint422 --> ExportedToColab: Guardar job_payload.json
    ExportedToColab --> ExecutedInColab: Notebook GPU o Numba
    ExecutedInColab --> [*]
    Succeeded200 --> [*]
    Rejected400 --> [*]
    SolverError422 --> [*]
```

## 4. Secuencia: Carga de Archivo, Análisis y Derivación a Colab

Ver versión interactiva: [api-sequence.html](diagrams/api-sequence.html)

```mermaid
sequenceDiagram
    participant U as Usuario
    participant API as FastAPI v1
    participant FP as FileParser
    participant G as Guardrails
    participant E as DomainEngine
    participant C as GoogleColab

    U->>API: POST /v1/data/parse-file
    API->>FP: parse_market_data_bytes
    FP-->>API: NormalizedMarketData JSON
    API-->>U: 200 OK dates, symbols, prices

    U->>API: POST /v1/analytics/monte-carlo n_simulations=250000
    API->>G: enforce_local_compute_guardrail
    G-->>API: ComputeLimitExceededError
    API-->>U: 422 + colab_handoff_hint

    U->>C: Cargar job_payload.json en notebook Colab
    C-->>U: job_result.json

    U->>API: POST /v1/analytics/monte-carlo n_simulations=5000
    API->>E: run_monte_carlo
    E-->>API: MonteCarloResult
    API-->>U: 200 OK
```

## 5. Jerarquía de Parametría (3 Niveles)

| Nivel | Fuente | Precedencia | Ejemplo |
|---|---|---|---|
| **1. Defaults de componente** | `config/financial_defaults.yaml` + env vars `MS_FIN_*` | Baja | `MS_FIN_MONTE_CARLO__DEFAULT_SIMULATIONS=10000` |
| **2. Override por instancia** | Constructores Python (`Portfolio(default_config=...)`) | Media | `RebalanceConfig(mode=RebalanceMode.WHOLE_SHARES)` |
| **3. Override por request** | Payload JSON / `payload_json` en form-data | Alta | `{"params": {"commission_bps": 5.0}}` |

## 6. Guía de Pruebas de Endpoints

Revisa los comandos listos para copiar y pegar (Windows PowerShell + `curl.exe` + Swagger UI) para probar **cada uno de los 14 endpoints** en [API_TESTING.md](API_TESTING.md).

## 7. Skills del Repositorio

- `.agents/skills/quant-portfolio-math/SKILL.md`: fórmulas, referencias bibliográficas (Markowitz, Sharpe, Ledoit-Wolf, He & Litterman, Idzorek, López de Prado) y guardrails numéricos.
- `.agents/skills/fastapi-quant-service/SKILL.md`: convenciones hexagonales stateless, FastAPI + Pydantic v2 y cascada de parametría.
- `.agents/skills/colab-compute-handoff/SKILL.md`: contrato JSON compartido y estándares para notebooks Colab.
- Skills complementarias del entorno: `archify`, `managing-python-dependencies`, `notebook-guidance`, `ml-best-practices`.
