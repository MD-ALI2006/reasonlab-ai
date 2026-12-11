"""Deterministic GRPO reward specs, evaluation, and step reward history endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query

from backend.app.schemas.rewards import RewardEvalRequest, RewardEvalResponse
from backend.app.services.artifact_service import load_training_logs
from backend.app.services.example_service import EXAMPLE_WARNING, get_example_training_logs
from backend.app.utils.grpo_rewards import (
    MAX_TOTAL_REWARD,
    MIN_TOTAL_REWARD,
    REWARD_SPECS,
    evaluate_completion_rewards,
)

router = APIRouter(prefix="/rewards", tags=["rewards"])


@router.get("/specs")
async def read_reward_specs():
    return {
        "min_total_reward": MIN_TOTAL_REWARD,
        "max_total_reward": MAX_TOTAL_REWARD,
        "reward_functions": REWARD_SPECS,
    }


@router.get("/history")
async def read_rewards_history(mode: Literal["real", "example"] = Query("real")):
    if mode == "example":
        logs = get_example_training_logs()
        warning = EXAMPLE_WARNING
        is_example = True
    else:
        logs, err = load_training_logs()
        if logs is None:
            return {
                "available": False,
                "is_example": False,
                "message": err,
                "reward_functions": REWARD_SPECS,
                "history": [],
            }
        warning = None
        is_example = False

    return {
        "available": True,
        "is_example": is_example,
        "warning": warning,
        "reward_functions": REWARD_SPECS,
        "history": [
            {
                "step": s.step,
                "reward_mean": s.reward_mean,
                "reward_std": s.reward_std,
                **s.reward_components,
            }
            for s in logs.steps
        ],
    }


@router.post("/evaluate", response_model=RewardEvalResponse)
async def evaluate_reward(req: RewardEvalRequest):
    return evaluate_completion_rewards(
        completion_text=req.completion_text,
        ground_truth_answer=req.ground_truth_answer,
    )
