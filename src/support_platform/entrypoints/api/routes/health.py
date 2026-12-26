"""Health and readiness probe endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from support_platform.adapters.persistence.database import DatabaseManager
from support_platform.entrypoints.api.dependencies import get_db_manager

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def liveness() -> dict[str, str]:
    """Liveness probe confirming the API process is running."""
    return {"status": "ok"}


@router.get("/ready")
async def readiness(
    response: Response,
    db_manager: DatabaseManager = Depends(get_db_manager),  # noqa: B008
) -> dict[str, str]:
    """Readiness probe verifying live PostgreSQL connectivity."""
    is_healthy = await db_manager.ping()
    if not is_healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "not_ready", "database": "unavailable"}
    return {"status": "ready", "database": "ok"}
