"""FastAPI application factory with centralized lifespan and security exception handlers."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from support_platform.adapters.persistence.database import DatabaseManager
from support_platform.config.settings import Settings, get_settings
from support_platform.entrypoints.api.routes.admin import router as admin_router
from support_platform.entrypoints.api.routes.auth import router as auth_router
from support_platform.entrypoints.api.routes.health import router as health_router
from support_platform.entrypoints.api.routes.support import router as support_router
from support_platform.shared.errors import (
    AuthenticationError,
    AuthorizationError,
    DomainValidationError,
    IdempotencyConflictError,
    RateLimitExceededError,
    ResourceNotFoundError,
)
from support_platform.shared.logging import configure_logging


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(AuthenticationError)
    async def handle_auth_error(_request: Request, exc: AuthenticationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"detail": exc.message},
        )

    @app.exception_handler(AuthorizationError)
    async def handle_authz_error(_request: Request, exc: AuthorizationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"detail": exc.message},
        )

    @app.exception_handler(ResourceNotFoundError)
    async def handle_not_found(_request: Request, exc: ResourceNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": exc.message},
        )

    @app.exception_handler(DomainValidationError)
    async def handle_validation(_request: Request, exc: DomainValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": exc.message},
        )

    @app.exception_handler(IdempotencyConflictError)
    async def handle_conflict(_request: Request, exc: IdempotencyConflictError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": exc.message},
        )

    @app.exception_handler(RateLimitExceededError)
    async def handle_rate_limit(_request: Request, exc: RateLimitExceededError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": exc.message},
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application without running implicit DDL."""
    resolved_settings = settings or get_settings()
    configure_logging(
        level=resolved_settings.log_level,
        log_format=resolved_settings.log_format,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db_manager = DatabaseManager(
            resolved_settings.database_url,
            pool_size=resolved_settings.database_pool_size,
            max_overflow=resolved_settings.database_max_overflow,
            pool_timeout=resolved_settings.database_pool_timeout_seconds,
            pool_recycle=resolved_settings.database_pool_recycle_seconds,
            echo=resolved_settings.database_echo,
        )
        app.state.settings = resolved_settings
        app.state.db_manager = db_manager
        try:
            yield
        finally:
            cp_manager = getattr(app.state, "checkpointer_manager", None)
            if cp_manager is not None:
                await cp_manager.close()
            await db_manager.dispose()

    app = FastAPI(
        title="Multi-Tenant AI Support Platform",
        version="0.1.0",
        lifespan=lifespan,
    )
    _register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(admin_router)
    app.include_router(support_router)
    return app


app = create_app()
