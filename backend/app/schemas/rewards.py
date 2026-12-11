"""Pydantic schemas for deterministic GRPO reward evaluation."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RewardEvalRequest(BaseModel):
    completion_text: str = Field(..., min_length=1, description="Model output containing <think> and <answer> tags")
    ground_truth_answer: str = Field(..., min_length=1, description="Expected GSM8K ground-truth answer")


class RewardSpec(BaseModel):
    name: str
    label: str
    min_score: float
    max_score: float
    weight: float
    description: str


class RewardEvalResponse(BaseModel):
    extracted_answer: str
    normalized_extracted_answer: str
    normalized_ground_truth: str
    is_correct: bool
    is_strict_format: bool
    is_soft_format: bool
    is_numeric: bool
    scores: dict[str, float]
    total_reward: float
    min_possible_reward: float
    max_possible_reward: float
