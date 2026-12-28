"""Domain and runtime exception hierarchy for ms-financial-tools."""

from __future__ import annotations

from typing import Any


class FinancialToolsError(Exception):
    """Base exception for all predictable errors in ms-financial-tools."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "FINANCIAL_TOOLS_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}


class DomainValidationError(FinancialToolsError):
    """Raised when financial invariants or inputs violate domain rules."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="DOMAIN_VALIDATION_ERROR", details=details)


class OptimizationError(FinancialToolsError):
    """Raised when a numerical solver fails to converge or problem is infeasible."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="OPTIMIZATION_ERROR", details=details)


class DataParsingError(FinancialToolsError):
    """Raised when uploaded CSV/XLSX/JSON market data cannot be normalized."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="DATA_PARSING_ERROR", details=details)


class ComputeLimitExceededError(FinancialToolsError):
    """Raised when a request exceeds local compute guardrails.

    The API translates this into HTTP 422 with a structured ``colab_handoff_hint``
    so callers can seamlessly move heavy jobs to Google Colab (or explicitly opt
    in with ``allow_heavy_local=True``).
    """

    def __init__(
        self,
        message: str,
        *,
        metric: str,
        requested: int | float,
        limit: int | float,
        colab_handoff_hint: dict[str, Any] | None = None,
    ) -> None:
        details: dict[str, Any] = {
            "metric": metric,
            "requested": requested,
            "limit": limit,
            "override_flag": "allow_heavy_local",
        }
        if colab_handoff_hint is not None:
            details["colab_handoff_hint"] = colab_handoff_hint
        super().__init__(message, code="COMPUTE_LIMIT_EXCEEDED", details=details)
        self.colab_handoff_hint = colab_handoff_hint
