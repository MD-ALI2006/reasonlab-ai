"""FastAPI entry point for ReasonLab AI."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.health import router as health_router
from backend.app.api.router import api_router
from backend.app.core.config import get_settings
from backend.app.core.exceptions import register_exception_handlers
from backend.app.core.logging_config import setup_logging
from backend.app.services.storage_service import init_db


def create_app() -> FastAPI:
    setup_logging()
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        description=(
            "Backend API connecting the Unsloth/TRL GRPO Colab training pipeline, "
            "SQLite experiment storage, deterministic reward verifier, and React research UI."
        ),
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(api_router)
    init_db()
    return application


app = create_app()
