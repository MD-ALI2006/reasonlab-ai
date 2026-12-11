"""Model status and Base-vs-GRPO comparison endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query

from backend.app.services.artifact_service import (
    load_base_results,
    load_comparison_report,
    load_grpo_results,
    load_sample_comparisons,
)
from backend.app.services.example_service import (
    EXAMPLE_WARNING,
    get_example_base_results,
    get_example_comparison_report,
    get_example_grpo_results,
    get_example_sample_comparisons,
)
from backend.app.services.inference_service import get_inference_status

router = APIRouter(prefix="/model", tags=["model"])


@router.get("/status")
async def read_model_status():
    inf = get_inference_status()
    return {
        "base_model": "unsloth/Qwen2.5-3B-Instruct",
        "target_model": "Qwen2.5-3B-GRPO",
        "model_ready": inf["available"],
        **inf,
    }


@router.get("/comparison")
async def read_model_comparison(
    mode: Literal["real", "example"] = Query("real"),
    filter_by: Literal[
        "all", "representative", "improved", "preserved_correct", "regressed", "both_incorrect"
    ] = Query("all"),
):
    if mode == "example":
        report = get_example_comparison_report()
        base_res = get_example_base_results()
        grpo_res = get_example_grpo_results()
        comp = get_example_sample_comparisons()
        warning = EXAMPLE_WARNING
        is_example = True
    else:
        report, err = load_comparison_report()
        if report is None:
            return {"available": False, "is_example": False, "message": err, "data": None}
        base_res, _ = load_base_results()
        grpo_res, _ = load_grpo_results()
        comp, _ = load_sample_comparisons()
        warning = None
        is_example = False

    samples = comp.samples if comp else []
    if filter_by == "representative" and comp:
        rep_set = set(comp.representative_sample_ids)
        samples = [s for s in samples if s.sample_id in rep_set]
    elif filter_by in ("improved", "preserved_correct", "regressed", "both_incorrect"):
        samples = [s for s in samples if s.outcome_category == filter_by]

    return {
        "available": True,
        "is_example": is_example,
        "warning": warning,
        "data": {
            "report": report.model_dump(),
            "base_results": base_res.model_dump(exclude={"records"}) if base_res else None,
            "grpo_results": grpo_res.model_dump(exclude={"records"}) if grpo_res else None,
            "outcome_counts": comp.outcome_counts if comp else {},
            "samples": [s.model_dump() for s in samples],
        },
    }
