"""FastAPI application factory for ms-financial-tools."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ms_financial_tools.api.v1 import analytics, data, portfolio
from ms_financial_tools.config import get_settings
from ms_financial_tools.exceptions import (
    ComputeLimitExceededError,
    DataParsingError,
    DomainValidationError,
    FinancialToolsError,
    OptimizationError,
)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="ms-financial-tools",
        version=settings.app.version,
        description=(
            "Stateless portfolio management, rebalancing, and quantitative financial "
            "analysis API with local compute guardrails and Google Colab handoff support."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:8000"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ComputeLimitExceededError)
    async def handle_compute_limit(_: Request, exc: ComputeLimitExceededError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            },
        )

    @app.exception_handler(DomainValidationError)
    async def handle_domain_validation(_: Request, exc: DomainValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"code": exc.code, "message": exc.message, "details": exc.details},
        )

    @app.exception_handler(DataParsingError)
    async def handle_data_parsing(_: Request, exc: DataParsingError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"code": exc.code, "message": exc.message, "details": exc.details},
        )

    @app.exception_handler(OptimizationError)
    async def handle_optimization(_: Request, exc: OptimizationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"code": exc.code, "message": exc.message, "details": exc.details},
        )

    @app.exception_handler(FinancialToolsError)
    async def handle_generic(_: Request, exc: FinancialToolsError) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"code": exc.code, "message": exc.message, "details": exc.details},
        )

    @app.get("/health", tags=["Health"], summary="Service health probe")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": settings.app.name,
            "version": settings.app.version,
        }

    app.include_router(portfolio.router)
    app.include_router(analytics.router)
    app.include_router(data.router)
    return app


app = create_app()
