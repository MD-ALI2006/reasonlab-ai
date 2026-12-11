"""System and training artifact status endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.services.artifact_service import get_artifact_status
from backend.app.services.inference_service import get_inference_status
from backend.app.utils.grpo_rewards import MAX_TOTAL_REWARD, REWARD_SPECS, SYSTEM_PROMPT

router = APIRouter(prefix="/status", tags=["status"])


@router.get("")
async def read_system_status():
    return {
        "project": "ReasonLab AI – Reasoning Reinforcement Learning with GRPO",
        "primary_model": "unsloth/Qwen2.5-3B-Instruct",
        "algorithm": "Group Relative Policy Optimization (GRPO)",
        "dataset": "openai/gsm8k (main)",
        "training_environment": "Kaggle Tesla T4 GPU (free tier; Colab notebook also provided)",
        "artifacts": get_artifact_status(),
        "inference": get_inference_status(),
        "system_prompt": SYSTEM_PROMPT,
        "reward_specs": REWARD_SPECS,
        "max_total_reward": MAX_TOTAL_REWARD,
    }
