"""Pydantic request and response models for Phase 4 FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    environment: str
    database_ready: bool


class DatasetStatsSchema(BaseModel):
    dataset_name: str = "openai/gsm8k"
    dataset_config: str = "main"
    seed: int | None = None
    raw_train_count: int | None = None
    raw_test_count: int | None = None
    train_dropped_invalid: int | None = None
    test_dropped_invalid: int | None = None
    leakage_overlap_detected: int | None = None
    leakage_removed: bool | None = None
    final_train_count: int | None = None
    final_eval_count: int | None = None
    avg_train_question_chars: float | None = None
    avg_test_question_chars: float | None = None


class DashboardSummaryResponse(BaseModel):
    data_source: Literal["real_colab_artifacts", "illustrative_example", "unavailable"]
    training_status: Literal["completed", "partial", "not_started"]
    current_model: str
    base_model: str
    dataset_statistics: dict[str, Any] | None = None
    latest_reward: float | None = None
    best_reward: float | None = None
    training_steps: int | None = None
    evaluation_accuracy: dict[str, float] | None = None
    format_compliance: dict[str, float] | None = None
    last_training_date: str | None = None
    artifacts_available: dict[str, bool]


class PlaygroundSolveRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=4000)
    ground_truth: str | None = Field(default=None, max_length=200)
    use_demo_mode: bool = Field(
        default=False,
        description="Explicitly opt into illustrative demo output only when live model is unavailable.",
    )


class PlaygroundSolveResponse(BaseModel):
    model_ready: bool
    source: Literal["live_colab_endpoint", "local_cuda_adapter", "explicit_demo_preview", "unavailable"]
    warning: str | None = None
    question: str
    raw_response: str | None = None
    explanation: str | None = None
    extracted_answer: str | None = None
    reward_breakdown: dict[str, Any] | None = None
    inference_metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationRunRequest(BaseModel):
    force_recompute: bool = True
