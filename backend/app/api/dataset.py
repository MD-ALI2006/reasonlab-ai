"""Dataset statistics and GSM8K sample explorer endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.services.artifact_service import load_dataset_stats
from backend.app.services.benchmark_service import get_benchmark_samples
from backend.app.utils.grpo_rewards import SYSTEM_PROMPT

router = APIRouter(prefix="/dataset", tags=["dataset"])


@router.get("/statistics")
async def read_dataset_statistics():
    stats, err = load_dataset_stats()
    samples = get_benchmark_samples()
    return {
        "dataset": "openai/gsm8k",
        "config": "main",
        "stats_available": stats is not None,
        "statistics": stats.model_dump() if stats else None,
        "stats_message": None if stats else err,
        "system_prompt": SYSTEM_PROMPT,
        "sample_count": len(samples),
        "samples": samples,
    }
