"""Health check endpoints (/api/health and /health)."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.core.config import get_settings
from backend.app.schemas.phase4 import HealthResponse
from backend.app.services.storage_service import init_db

router = APIRouter(tags=["health"])


async def _health_payload() -> HealthResponse:
    settings = get_settings()
    db_ok = True
    try:
        init_db()
    except Exception:
        db_ok = False
    return HealthResponse(
        status="ok",
        service="reasonlab-ai-backend",
        version=settings.app_version,
        environment=settings.environment,
        database_ready=db_ok,
    )


@router.get("/health", response_model=HealthResponse)
async def health_check_root():
    return await _health_payload()


@router.get("/api/health", response_model=HealthResponse)
async def health_check_api():
    return await _health_payload()
