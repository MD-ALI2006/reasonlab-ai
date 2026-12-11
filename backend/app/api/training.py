"""Training status, metrics, SQLite experiment history, and Colab import endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, File, Query, UploadFile

from backend.app.core.exceptions import AppError
from backend.app.services.artifact_service import (
    get_artifact_status,
    load_training_logs,
    save_uploaded_artifact_file,
)
from backend.app.services.example_service import EXAMPLE_WARNING, get_example_training_logs
from backend.app.services.storage_service import list_training_history

router = APIRouter(prefix="/training", tags=["training"])


@router.get("/status")
async def read_training_status():
    art_status = get_artifact_status()
    return {
        "training_completed": art_status["training_completed"],
        "training_environment": "Kaggle Tesla T4 GPU (free tier; Colab notebook also provided)",
        "artifacts": art_status,
    }


@router.get("/metrics")
async def read_training_metrics(mode: Literal["real", "example"] = Query("real")):
    if mode == "example":
        logs = get_example_training_logs()
        warning = EXAMPLE_WARNING
        is_example = True
    else:
        logs, err = load_training_logs()
        if logs is None:
            return {"available": False, "is_example": False, "message": err, "data": None}
        warning = None
        is_example = False

    steps = logs.steps
    return {
        "available": True,
        "is_example": is_example,
        "warning": warning,
        "data": {
            "manifest": logs.manifest.model_dump(),
            "summary": logs.summary.model_dump(),
            "training_steps": [s.step for s in steps],
            "reward_progression": [
                {"step": s.step, "reward_mean": s.reward_mean, "reward_std": s.reward_std}
                for s in steps
            ],
            "reward_component_breakdown": [
                {"step": s.step, **s.reward_components} for s in steps
            ],
            "loss_values": [{"step": s.step, "loss": s.loss, "kl": s.kl} for s in steps],
            "learning_rate": [{"step": s.step, "learning_rate": s.learning_rate} for s in steps],
            "gpu_info": {
                "gpu_name": logs.manifest.gpu_name,
                "gpu_vram_gb": logs.manifest.gpu_vram_gb,
                "memory_trace": [
                    {
                        "step": s.step,
                        "allocated_mb": s.gpu_memory_allocated_mb,
                        "peak_mb": s.gpu_memory_peak_mb,
                    }
                    for s in steps
                ],
            },
            "steps": [s.model_dump() for s in steps],
        },
    }


@router.get("/history")
async def read_training_history():
    """Return SQLite-persisted training sessions, evaluation records, and import logs."""
    return list_training_history()


@router.post("/import")
async def import_colab_artifacts(files: list[UploadFile] = File(...)):
    """Import Colab-exported .zip, .json, or .csv files and sync experiment history to SQLite."""
    if not files:
        raise AppError("No files provided for Colab import.", status_code=400)

    saved_all: list[str] = []
    for upload in files:
        content = await upload.read()
        if not upload.filename:
            raise AppError("Uploaded file is missing a filename.", status_code=400)
        res = save_uploaded_artifact_file(upload.filename, content)
        saved_all.extend(res["saved_files"])
    return {"status": "imported", "saved_files": saved_all}
