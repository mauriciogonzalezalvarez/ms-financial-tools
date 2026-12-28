"""Helpers to guard local compute budgets and generate Google Colab handoff hints."""

from __future__ import annotations

from typing import Any

from ms_financial_tools.exceptions import ComputeLimitExceededError

NOTEBOOK_MAP: dict[str, str] = {
    "monte_carlo": "notebooks/colab/01_monte_carlo_gpu_colab.ipynb",
    "efficient_frontier": "notebooks/colab/02_portfolio_optimization_colab.ipynb",
    "optimization": "notebooks/colab/02_portfolio_optimization_colab.ipynb",
}


def build_colab_handoff_hint(
    *,
    operation: str,
    payload: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    """Build a structured hint pointing callers to the matching Colab notebook."""
    return {
        "recommended_runtime": "google_colab",
        "notebook_path": NOTEBOOK_MAP.get(
            operation, "notebooks/colab/02_portfolio_optimization_colab.ipynb"
        ),
        "reason": reason,
        "instructions": (
            "Save `payload` as `job_payload.json`, upload it to the recommended "
            "Google Colab notebook (Runtime -> Change runtime type -> GPU if available), "
            "and export `job_result.json` back to your local workflow. To force local "
            "execution anyway, re-send the request with `allow_heavy_local=true`."
        ),
        "payload": payload,
    }


def enforce_local_compute_guardrail(
    *,
    operation: str,
    metric: str,
    requested: int,
    limit: int,
    allow_heavy_local: bool,
    payload: dict[str, Any],
) -> None:
    """Raise HTTP-422-mapped ``ComputeLimitExceededError`` if local limits are exceeded."""
    if allow_heavy_local or requested <= limit:
        return
    reason = (
        f"Requested {metric}={requested} exceeds local guardrail ({limit}). "
        "Offload to Google Colab or set allow_heavy_local=true."
    )
    hint = build_colab_handoff_hint(operation=operation, payload=payload, reason=reason)
    raise ComputeLimitExceededError(
        reason,
        metric=metric,
        requested=requested,
        limit=limit,
        colab_handoff_hint=hint,
    )
