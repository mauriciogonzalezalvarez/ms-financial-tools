---
name: colab-compute-handoff
description: Patterns for reusing ms-financial-tools domain modules in Google Colab, enforcing local compute guardrails, and exchanging reproducible JSON payloads between the local API and Colab GPU/CPU notebooks.
---

# Colab Compute Handoff Skill

Use this skill when updating compute guardrails (`adapters/colab/handoff.py`) or authoring notebooks in `notebooks/colab/`.

## Standard Exchange Contract
- The normalized JSON format returned by `/v1/data/parse-file` and `/v1/data/sample` (`dates`, `symbols`, `prices`) is the exact schema consumed by both local API endpoints and Colab notebooks.
- When a local request exceeds `compute_guardrails` (`max_simulations_local`, `max_assets_local`, `max_frontier_points_local`) and `allow_heavy_local` is `false`, return HTTP `422` with:
  - `recommended_runtime`: `"google_colab"`
  - `notebook_path`: matching `.ipynb` under `notebooks/colab/`
  - `payload`: normalized JSON payload ready to save as `job_payload.json`.

## Notebook Standards (aligned with `notebook-guidance`)
1. Early setup cell installs/imports required libraries cleanly (and installs `numba` or `cupy` only when GPU acceleration is requested).
2. Always keep a deterministic `seed` so Colab results can be compared directly against local CPU runs.
3. Structure notebooks in small logical chunks: Setup → Load `job_payload.json` → Compute (CPU vs GPU/Numba benchmark) → Visualize → Export `job_result.json`.
4. Never embed secrets, API keys, or hardcoded user credentials inside committed notebooks.
