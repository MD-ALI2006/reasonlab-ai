"""Pydantic schemas for training telemetry and Phase 3 evaluation & comparison artifacts."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class RunManifest(BaseModel):
    run_id: str
    created_at: str
    model_name: str
    base_model: str
    dataset_name: str = "openai/gsm8k"
    dataset_config: str = "main"
    gpu_name: str
    gpu_vram_gb: float | None = None
    framework_versions: dict[str, str] = Field(default_factory=dict)
    grpo_config: dict[str, Any] = Field(default_factory=dict)
    lora_config: dict[str, Any] = Field(default_factory=dict)
    dataset_stats: dict[str, Any] = Field(default_factory=dict)
    training_duration_seconds: float | None = None
    total_steps: int = 0
    adapter_saved: bool = False
    adapter_path: str | None = None
    notes: str | None = None


class TrainingStepLog(BaseModel):
    step: int
    epoch: float | None = None
    loss: float | None = None
    reward_mean: float | None = None
    reward_std: float | None = None
    kl: float | None = None
    completion_length: float | None = None
    learning_rate: float | None = None
    grad_norm: float | None = None
    gpu_memory_allocated_mb: float | None = None
    gpu_memory_peak_mb: float | None = None
    elapsed_seconds: float | None = None
    reward_components: dict[str, float] = Field(default_factory=dict)


class TrainingLogsSummary(BaseModel):
    total_steps: int
    initial_reward_mean: float | None = None
    final_reward_mean: float | None = None
    peak_reward_mean: float | None = None
    final_loss: float | None = None
    avg_completion_length: float | None = None


class TrainingLogsArtifact(BaseModel):
    data_source: Literal["real_colab_training", "illustrative_example"] = "real_colab_training"
    manifest: RunManifest
    steps: list[TrainingStepLog]
    summary: TrainingLogsSummary


class RewardBreakdown(BaseModel):
    correctness_reward_func: float
    format_reward_func: float
    reasoning_structure_reward_func: float
    numeric_answer_reward_func: float
    total_reward: float


class EvaluationRecord(BaseModel):
    sample_id: int
    question: str
    ground_truth: str
    response: str
    extracted_answer: str
    normalized_extracted_answer: str = ""
    is_correct: bool
    is_strict_format: bool = False
    is_soft_format: bool = False
    response_length_chars: int = 0
    inference_time_seconds: float = 0.0
    rewards: RewardBreakdown
    eval_error: str | None = None


class ModelEvaluationResults(BaseModel):
    data_source: Literal["real_colab_evaluation", "illustrative_example"] = "real_colab_evaluation"
    evaluated_at: str
    model_label: str
    model_role: Literal["base", "grpo"]
    adapter_path: str | None = None
    dataset_name: str = "openai/gsm8k"
    eval_split: str = "test"
    seed: int = 3407
    decoding: dict[str, Any] = Field(default_factory=dict)
    total_questions: int
    correct_answers: int
    incorrect_answers: int
    evaluation_errors: int = 0
    accuracy: float
    strict_format_compliance: float
    soft_format_compliance: float
    numeric_answer_rate: float
    avg_response_length_chars: float
    avg_reasoning_chars: float
    avg_inference_time_seconds: float
    total_inference_time_seconds: float
    avg_correctness_reward: float
    avg_format_reward: float
    avg_reasoning_structure_reward: float
    avg_numeric_answer_reward: float
    avg_total_reward: float
    records: list[EvaluationRecord] = Field(default_factory=list)


class ComparisonReportArtifact(BaseModel):
    data_source: Literal["real_colab_evaluation", "illustrative_example"] = "real_colab_evaluation"
    evaluated_at: str
    dataset_name: str = "openai/gsm8k"
    eval_split: str = "test"
    total_questions: int
    base_model: str
    grpo_model: str
    base_accuracy: float
    grpo_accuracy: float
    accuracy_improvement_pp: float
    base_correctness_reward: float
    grpo_correctness_reward: float
    correctness_reward_delta: float
    base_format_compliance: float
    grpo_format_compliance: float
    format_compliance_delta_pp: float
    base_soft_format_compliance: float
    grpo_soft_format_compliance: float
    base_avg_inference_time_s: float
    grpo_avg_inference_time_s: float
    inference_time_delta_s: float
    base_avg_response_length_chars: float
    grpo_avg_response_length_chars: float
    response_length_delta_chars: float
    base_avg_total_reward: float
    grpo_avg_total_reward: float
    avg_total_reward_delta: float
    outcome_verdict: str
    honest_explanation: str


class SampleComparisonItem(BaseModel):
    sample_id: int
    question: str
    ground_truth: str
    outcome_category: Literal["improved", "preserved_correct", "regressed", "both_incorrect"]
    accuracy_improved: bool
    format_improved: bool
    base_response: str
    base_final_answer: str
    base_correct: bool
    base_rewards: RewardBreakdown
    base_inference_time_s: float
    grpo_response: str
    grpo_final_answer: str
    grpo_correct: bool
    grpo_rewards: RewardBreakdown
    grpo_inference_time_s: float


class SampleComparisonsArtifact(BaseModel):
    data_source: Literal["real_colab_evaluation", "illustrative_example"] = "real_colab_evaluation"
    evaluated_at: str
    dataset_name: str = "openai/gsm8k"
    eval_split: str = "test"
    outcome_counts: dict[str, int] = Field(default_factory=dict)
    representative_sample_ids: list[int] = Field(default_factory=list)
    samples: list[SampleComparisonItem]
