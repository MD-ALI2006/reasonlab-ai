"""Evaluation recomputation & SQLite recording endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.core.config import get_settings
from backend.app.core.exceptions import AppError
from backend.app.services.artifact_service import (
    load_base_results,
    load_grpo_results,
    load_training_logs,
)
from backend.app.services.storage_service import record_evaluation_result
from training.src.evaluate import save_phase3_evaluation_bundle

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.post("/run")
async def run_evaluation_comparison():
    """Recompute comparison_report.json and sample_comparisons.json from real base/grpo results."""
    base_res, base_err = load_base_results()
    grpo_res, grpo_err = load_grpo_results()
    if base_res is None or grpo_res is None:
        missing = [m for m in (base_err, grpo_err) if m]
        raise AppError(
            "Cannot run evaluation comparison until both base_model_results.json and "
            "grpo_model_results.json are imported from Google Colab. Details: " + "; ".join(missing),
            status_code=404,
            code="evaluation_artifacts_missing",
        )

    artifacts_dir = get_settings().artifacts_dir
    bundle = save_phase3_evaluation_bundle(
        base_results=base_res.model_dump(),
        grpo_results=grpo_res.model_dump(),
        output_dirs=[artifacts_dir],
    )
    logs, _ = load_training_logs()
    run_id = logs.manifest.run_id if logs else None
    record_evaluation_result(bundle["comparison_report"], run_id=run_id)
    return {
        "status": "completed",
        "comparison_report": bundle["comparison_report"],
        "outcome_counts": bundle["sample_comparisons"]["outcome_counts"],
    }
