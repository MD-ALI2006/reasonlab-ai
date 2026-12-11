"""Dashboard summary endpoint."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query

from backend.app.schemas.phase4 import DashboardSummaryResponse
from backend.app.services.artifact_service import (
    get_artifact_status,
    load_comparison_report,
    load_dataset_stats,
    load_training_logs,
)
from backend.app.services.example_service import (
    get_example_comparison_report,
    get_example_training_logs,
)

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get("/summary", response_model=DashboardSummaryResponse)
async def read_dashboard_summary(mode: Literal["real", "example"] = Query("real")):
    status = get_artifact_status()
    if mode == "example":
        logs = get_example_training_logs()
        report = get_example_comparison_report()
        return DashboardSummaryResponse(
            data_source="illustrative_example",
            training_status="completed",
            current_model=logs.manifest.model_name,
            base_model=logs.manifest.base_model,
            dataset_statistics={
                "dataset_name": "openai/gsm8k",
                "final_train_count": 7473,
                "final_eval_count": report.total_questions,
            },
            latest_reward=logs.summary.final_reward_mean,
            best_reward=logs.summary.peak_reward_mean,
            training_steps=logs.summary.total_steps,
            evaluation_accuracy={
                "base": report.base_accuracy,
                "grpo": report.grpo_accuracy,
                "improvement_pp": report.accuracy_improvement_pp,
            },
            format_compliance={
                "base": report.base_format_compliance,
                "grpo": report.grpo_format_compliance,
                "delta_pp": report.format_compliance_delta_pp,
            },
            last_training_date=logs.manifest.created_at,
            artifacts_available=status["files"],
        )

    logs, _ = load_training_logs()
    report, _ = load_comparison_report()
    stats, _ = load_dataset_stats()

    if logs is None and report is None:
        t_status = "not_started"
        source = "unavailable"
    elif logs is not None and report is not None:
        t_status = "completed"
        source = "real_colab_artifacts"
    else:
        t_status = "partial"
        source = "real_colab_artifacts"

    return DashboardSummaryResponse(
        data_source=source,
        training_status=t_status,
        current_model=logs.manifest.model_name if logs else "unsloth/Qwen2.5-3B-Instruct (Not Yet Fine-Tuned)",
        base_model=logs.manifest.base_model if logs else "unsloth/Qwen2.5-3B-Instruct",
        dataset_statistics=stats.model_dump() if stats else None,
        latest_reward=logs.summary.final_reward_mean if logs else None,
        best_reward=logs.summary.peak_reward_mean if logs else None,
        training_steps=logs.summary.total_steps if logs else None,
        evaluation_accuracy={
            "base": report.base_accuracy,
            "grpo": report.grpo_accuracy,
            "improvement_pp": report.accuracy_improvement_pp,
        }
        if report
        else None,
        format_compliance={
            "base": report.base_format_compliance,
            "grpo": report.grpo_format_compliance,
            "delta_pp": report.format_compliance_delta_pp,
        }
        if report
        else None,
        last_training_date=logs.manifest.created_at if logs else None,
        artifacts_available=status["files"],
    )
