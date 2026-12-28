# ADR 0001: Ejecución Local Vectorizada vs. Derivación a Google Colab

- **Estado:** Aceptado
- **Fecha:** 2026-12-27
- **Contexto:** `ms-financial-tools` corre inicialmente en local de forma **stateless**, pero incluye simulaciones de Monte Carlo, frontera eficiente con alta resolución y optimizaciones matriciales que pueden crecer rápidamente en tiempo o memoria según el número de activos ($N$), simulaciones ($S$) y horizonte ($T$).

## Opciones Evaluadas

### Opción A — Solo ejecución local (NumPy/SciPy en CPU)
- **Ventajas:** Cero latencia de red, privacidad total de datos, sin gestión de túneles ni sesiones externas.
- **Limitaciones:** Simulaciones masivas ($S \ge 100{,}000$, $N \ge 50$) o búsquedas de frontera con $N$ grande saturan la CPU local.

### Opción B — Bridge HTTP remoto automático hacia un worker en Google Colab
- **Ventajas:** Transparencia aparente para el cliente HTTP.
- **Desventajas:** Las sesiones gratuitas de Colab son efímeras, se desconectan por inactividad, exponen puertos mediante túneles temporales y añaden riesgo de seguridad/complejidad operativa innecesaria para un entorno local.

### Opción C (Elegida) — Paquete agnóstico + Guardrails locales + Handoff JSON a Notebooks Colab
- **Descripción:**
  1. El núcleo matemático (`src/ms_financial_tools/domain/`) no depende de FastAPI ni de I/O HTTP, por lo que puede importarse o replicarse directamente en Colab.
  2. La API local aplica guardrails configurables (`config/financial_defaults.yaml`):
     - `max_simulations_local: 50000`
     - `max_assets_local: 50`
     - `max_frontier_points_local: 200`
  3. Cuando un request excede estos límites (y no envía `allow_heavy_local=true`), la API responde **HTTP `422`** con `colab_handoff_hint` incluyendo el payload normalizado y la ruta del notebook correspondiente en `notebooks/colab/`.

## Comparativa Resumida

| Criterio | Local Vectorizado (CPU) | Colab Handoff (Notebooks) | Bridge HTTP a Colab |
|---|---|---|---|
| Latencia en tareas normales | Muy baja (< 50–300 ms) | Alta (manual) | Media-Alta |
| Escalabilidad ($S > 100k$, GPU) | Limitada por hardware local | Alta (T4/L4/Numba/CuPy) | Alta pero inestable |
| Privacidad de datos | Total (no sale del equipo) | Usuario decide qué subir | Riesgo por túnel externo |
| Estabilidad / Mantenimiento | Muy alta | Alta (archivos JSON) | Baja (sesiones efímeras) |
| Costo | Gratis (hardware local) | Gratis (cuota) / Pro opcional | Gratis pero frágil |

## Consecuencias

- El 99% de los flujos cotidianos (rebalanceo, métricas, backtesting, optimización hasta 50 activos y Monte Carlo hasta 50.000 simulaciones) se resuelven localmente en milisegundos.
- Los procesos pesados cuentan con una ruta documentada, reproducible (`seed` fijo) y sin acoplar el servidor local a túneles externos.
- El usuario siempre puede forzar la ejecución local usando `allow_heavy_local: true` o ajustando los límites en `config/financial_defaults.yaml` / variables `MS_FIN_*`.
