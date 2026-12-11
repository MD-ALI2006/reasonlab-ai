"""Central API router aggregating all /api endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api import (
    artifacts,
    benchmark,
    dashboard,
    dataset,
    evaluation,
    inference,
    model,
    playground,
    reports,
    rewards,
    status,
    training,
)

api_router = APIRouter(prefix="/api")
api_router.include_router(dashboard.router)
api_router.include_router(training.router)
api_router.include_router(rewards.router)
api_router.include_router(dataset.router)
api_router.include_router(model.router)
api_router.include_router(playground.router)
api_router.include_router(evaluation.router)
api_router.include_router(reports.router)
api_router.include_router(status.router)
api_router.include_router(artifacts.router)
api_router.include_router(benchmark.router)
api_router.include_router(inference.router)
