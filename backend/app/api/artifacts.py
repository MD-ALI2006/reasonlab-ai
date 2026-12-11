"""Artifact loading, Phase 3 evaluation/comparison, upload, and reset endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, File, Query, UploadFile

from backend.app.core.exceptions import AppError
from backend.app.services.artifact_service import (
    load_base_results,
    load_comparison_report,
    load_grpo_results,
    load_sample_comparisons,
    load_training_logs,
    reset_artifacts,
    save_uploaded_artifact_file,
)
from backend.app.services.example_service import (
    EXAMPLE_WARNING,
    get_example_base_results,
    get_example_comparison_report,
    get_example_grpo_results,
    get_example_sample_comparisons,
    get_example_training_logs,
)

router = APIRouter(prefix="/artifacts", tags=["artifacts"])


@router.get("/training-logs")
async def read_training_logs(mode: Literal["real", "example"] = Query("real")):
    if mode == "example":
        return {
            "available": True,
            "is_example": True,
            "warning": EXAMPLE_WARNING,
            "data": get_example_training_logs().model_dump(),
        }
    artifact, err = load_training_logs()
    if artifact is None:
        return {"available": False, "is_example": False, "message": err, "data": None}
    return {"available": True, "is_example": False, "warning": None, "data": artifact.model_dump()}


@router.get("/evaluation")
async def read_evaluation_report(mode: Literal["real", "example"] = Query("real")):
    """Return comparison_report.json alongside base & GRPO model summaries."""
    if mode == "example":
        return {
            "available": True,
            "is_example": True,
            "warning": EXAMPLE_WARNING,
            "data": {
                "report": get_example_comparison_report().model_dump(),
                "base_results": get_example_base_results().model_dump(exclude={"records"}),
                "grpo_results": get_example_grpo_results().model_dump(exclude={"records"}),
            },
        }

    report, err = load_comparison_report()
    if report is None:
        return {"available": False, "is_example": False, "message": err, "data": None}
    base_res, _ = load_base_results()
    grpo_res, _ = load_grpo_results()
    return {
        "available": True,
        "is_example": False,
        "warning": None,
        "data": {
            "report": report.model_dump(),
            "base_results": base_res.model_dump(exclude={"records"}) if base_res else None,
            "grpo_results": grpo_res.model_dump(exclude={"records"}) if grpo_res else None,
        },
    }


@router.get("/base-results")
async def read_base_results(mode: Literal["real", "example"] = Query("real")):
    if mode == "example":
        return {
            "available": True,
            "is_example": True,
            "warning": EXAMPLE_WARNING,
            "data": get_example_base_results().model_dump(),
        }
    artifact, err = load_base_results()
    if artifact is None:
        return {"available": False, "is_example": False, "message": err, "data": None}
    return {"available": True, "is_example": False, "warning": None, "data": artifact.model_dump()}


@router.get("/grpo-results")
async def read_grpo_results(mode: Literal["real", "example"] = Query("real")):
    if mode == "example":
        return {
            "available": True,
            "is_example": True,
            "warning": EXAMPLE_WARNING,
            "data": get_example_grpo_results().model_dump(),
        }
    artifact, err = load_grpo_results()
    if artifact is None:
        return {"available": False, "is_example": False, "message": err, "data": None}
    return {"available": True, "is_example": False, "warning": None, "data": artifact.model_dump()}


@router.get("/comparisons")
async def read_sample_comparisons(
    mode: Literal["real", "example"] = Query("real"),
    filter_by: Literal[
        "all", "representative", "improved", "preserved_correct", "regressed", "both_incorrect"
    ] = Query("all"),
):
    if mode == "example":
        artifact = get_example_sample_comparisons()
        warning = EXAMPLE_WARNING
        is_example = True
    else:
        artifact, err = load_sample_comparisons()
        if artifact is None:
            return {"available": False, "is_example": False, "message": err, "data": None}
        warning = None
        is_example = False

    samples = artifact.samples
    if filter_by == "representative":
        rep_set = set(artifact.representative_sample_ids)
        samples = [s for s in samples if s.sample_id in rep_set]
    elif filter_by in ("improved", "preserved_correct", "regressed", "both_incorrect"):
        samples = [s for s in samples if s.outcome_category == filter_by]

    payload = artifact.model_dump()
    payload["samples"] = [s.model_dump() for s in samples]
    payload["total_unfiltered_samples"] = len(artifact.samples)
    return {"available": True, "is_example": is_example, "warning": warning, "data": payload}


@router.post("/upload")
async def upload_artifacts(files: list[UploadFile] = File(...)):
    if not files:
        raise AppError("No files provided.", status_code=400)

    saved_all: list[str] = []
    for upload in files:
        content = await upload.read()
        if not upload.filename:
            raise AppError("Uploaded file is missing a filename.", status_code=400)
        result = save_uploaded_artifact_file(upload.filename, content)
        saved_all.extend(result["saved_files"])
    return {"status": "ok", "saved_files": saved_all}


@router.delete("/reset")
async def clear_uploaded_artifacts():
    removed = reset_artifacts()
    return {"status": "ok", "removed_files": removed}
