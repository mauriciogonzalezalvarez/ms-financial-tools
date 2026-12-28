# Guía de Pruebas de Endpoints (`ms-financial-tools`)

Todos los ejemplos están listos para ejecutarse en **Windows PowerShell** contra la API local en `http://127.0.0.1:8000`.

## 0. Levantar la API local

```powershell
uv run uvicorn ms_financial_tools.api.main:app --reload
```

- **Swagger UI (recomendado para explorar visualmente):** http://127.0.0.1:8000/docs
- **ReDoc:** http://127.0.0.1:8000/redoc
- **Demo CLI del ejercicio core (sin HTTP):**
  ```powershell
  uv run python examples/rebalance_demo.py
  ```

---

## Preparar un dataset de ejemplo y un CSV temporal en PowerShell

Ejecuta esto una sola vez en tu ventana de PowerShell para reutilizar `$sample` y `sample_prices.csv` en los comandos de prueba:

```powershell
$BASE = "http://127.0.0.1:8000"
$sample = Invoke-RestMethod "$BASE/v1/data/sample?n_days=120"
$weights = @{ META = 0.25; AAPL = 0.25; MSFT = 0.25; NVDA = 0.25 }

# Crear un CSV wide temporal para probar endpoints /parse-file y /from-file
@(
  "date,META,AAPL,MSFT,NVDA",
  "2026-12-22,570,225,415,130",
  "2026-12-23,575,228,418,133",
  "2026-12-24,580,230,420,135"
) | Set-Content -Path "sample_prices.csv" -Encoding UTF8
```

---

## 1. Salud, Configuración y Datos

### 1.1 `GET /health`
```powershell
Invoke-RestMethod "$BASE/health" | ConvertTo-Json
```

### 1.2 `GET /v1/config/defaults`
Inspecciona los defaults activos de nivel 1 (`config/financial_defaults.yaml` + env vars `MS_FIN_*`).
```powershell
Invoke-RestMethod "$BASE/v1/config/defaults" | ConvertTo-Json -Depth 5
```

### 1.3 `GET /v1/data/sample`
Obtiene un dataset determinístico offline (ideal para probar sin conexión).
```powershell
Invoke-RestMethod "$BASE/v1/data/sample?n_days=60&seed=42" | ConvertTo-Json -Depth 4
```

### 1.4 `POST /v1/data/parse-file`
Normaliza archivos `.csv`, `.xlsx`, `.xls` o `.json` (formato *wide* o *long*) al esquema JSON estándar.
```powershell
curl.exe -s -X POST "$BASE/v1/data/parse-file" -F "file=@sample_prices.csv"
```

---

## 2. Cartera y Rebalanceo (`/v1/portfolio/*`)

### 2.1 `POST /v1/portfolio/rebalance`
Ejemplo con liquidación de `MSFT` (fuera del target), compra nueva de `NVDA`, aporte de caja (`cash_flow`) y modo `whole_shares` con `greedy_allocate` y comisiones:
```powershell
$body = @{
  holdings = @(
    @{ symbol = "META"; shares = 10; current_price = 580.0 },
    @{ symbol = "AAPL"; shares = 15; current_price = 230.0 },
    @{ symbol = "MSFT"; shares = 2;  current_price = 420.0 }
  )
  target_allocations = @{ META = 0.35; AAPL = 0.50; NVDA = 0.15 }
  latest_prices      = @{ META = 580.0; AAPL = 230.0; MSFT = 420.0; NVDA = 135.0 }
  cash               = 500.0
  cash_flow          = 1000.0
  params = @{
    mode                 = "whole_shares"
    residual_cash_policy = "greedy_allocate"
    drift_threshold      = 0.01
    commission_bps       = 5.0
    fixed_fee            = 1.0
  }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri "$BASE/v1/portfolio/rebalance" `
  -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

### 2.2 `POST /v1/portfolio/rebalance/from-file`
Toma los últimos precios disponibles desde `sample_prices.csv` y ejecuta el rebalanceo:
```powershell
$payloadJson = '{"holdings":[{"symbol":"META","shares":10},{"symbol":"AAPL","shares":20}],"target_allocations":{"META":0.4,"AAPL":0.6}}'
curl.exe -s -X POST "$BASE/v1/portfolio/rebalance/from-file" `
  -F "file=@sample_prices.csv" `
  -F "payload_json=$payloadJson"
```

---

## 3. Análisis Cuantitativo (`/v1/analytics/*`)

### 3.1 `POST /v1/analytics/monte-carlo` (Ejecución local)
```powershell
$body = @{
  prices           = $sample.prices
  weights          = $weights
  initial_value    = 10000
  target_value     = 12000
  n_simulations    = 2000
  horizon_days     = 252
  method           = "gbm"   # o "block_bootstrap"
  confidence_level = 0.95
  seed             = 42
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri "$BASE/v1/analytics/monte-carlo" `
  -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

### 3.2 `POST /v1/analytics/monte-carlo` (Probar guardrail `422` → Google Colab)
```powershell
$heavyBody = @{
  prices        = $sample.prices
  weights       = $weights
  n_simulations = 250000
} | ConvertTo-Json -Depth 5

try {
  Invoke-RestMethod -Method Post -Uri "$BASE/v1/analytics/monte-carlo" `
    -ContentType "application/json" -Body $heavyBody
} catch {
  $_.ErrorDetails.Message
}
```
> Para forzar ejecución local pese al límite, agrega `allow_heavy_local = $true` al payload.

### 3.3 `POST /v1/analytics/efficient-frontier`
```powershell
$body = @{
  prices            = $sample.prices
  risk_free_rate    = 0.04
  covariance_method = "ledoit_wolf"  # ledoit_wolf | sample | ewma
  n_points          = 15
  target_return     = 0.14
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri "$BASE/v1/analytics/efficient-frontier" `
  -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

### 3.4 `POST /v1/analytics/efficient-frontier/from-file`
```powershell
curl.exe -s -X POST "$BASE/v1/analytics/efficient-frontier/from-file" `
  -F "file=@sample_prices.csv" `
  -F 'payload_json={"n_points":10,"risk_free_rate":0.04}'
```

### 3.5 `POST /v1/analytics/optimize/risk-parity`
```powershell
$body = @{
  prices         = $sample.prices
  risk_free_rate = 0.04
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri "$BASE/v1/analytics/optimize/risk-parity" `
  -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

### 3.6 `POST /v1/analytics/optimize/hrp`
```powershell
$body = @{
  prices         = $sample.prices
  linkage_method = "single"   # single | complete | average | ward
  risk_free_rate = 0.04
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri "$BASE/v1/analytics/optimize/hrp" `
  -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

### 3.7 `POST /v1/analytics/optimize/black-litterman`
Incluye una view relativa (con confianza Idzorek) y una view absoluta:
```powershell
$body = @{
  prices         = $sample.prices
  market_weights = $weights
  tau            = 0.05
  risk_aversion  = 2.5
  views = @(
    @{ assets = @{ META = 1.0; AAPL = -1.0 }; expected_return = 0.04; confidence = 0.65 },
    @{ assets = @{ NVDA = 1.0 };              expected_return = 0.22 }
  )
} | ConvertTo-Json -Depth 6

Invoke-RestMethod -Method Post -Uri "$BASE/v1/analytics/optimize/black-litterman" `
  -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

### 3.8 `POST /v1/analytics/metrics`
```powershell
$body = @{
  prices           = $sample.prices
  dates            = $sample.dates
  weights          = $weights
  benchmark_prices = $sample.prices.AAPL
  risk_free_rate   = 0.04
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri "$BASE/v1/analytics/metrics" `
  -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

### 3.9 `POST /v1/analytics/backtest`
```powershell
$body = @{
  prices              = $sample.prices
  dates               = $sample.dates
  target_weights      = $weights
  initial_value       = 10000
  rebalance_frequency = "quarterly"   # none | monthly | quarterly | yearly | threshold
  drift_threshold     = 0.05
  commission_bps      = 5.0
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri "$BASE/v1/analytics/backtest" `
  -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 5
```

---

## Limpiar el CSV temporal

```powershell
Remove-Item -Path "sample_prices.csv" -ErrorAction SilentlyContinue
```
