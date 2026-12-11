"""GSM8K dataset explorer endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.services.benchmark_service import get_benchmark_samples

router = APIRouter(prefix="/benchmark", tags=["benchmark"])


@router.get("/samples")
async def list_benchmark_samples():
    samples = get_benchmark_samples()
    return {
        "dataset": "openai/gsm8k",
        "split": "test",
        "count": len(samples),
        "samples": samples,
    }
