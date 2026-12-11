"""Honest model inference status & comparison endpoints."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.schemas.inference import (
    InferenceCompareRequest,
    InferenceCompareResponse,
    InferenceStatusResponse,
)
from backend.app.services.inference_service import get_inference_status, run_live_comparison

router = APIRouter(prefix="/inference", tags=["inference"])


@router.get("/status", response_model=InferenceStatusResponse)
async def read_inference_status():
    return get_inference_status()


@router.post("/compare", response_model=InferenceCompareResponse)
async def compare_inference(req: InferenceCompareRequest):
    return await run_live_comparison(question=req.question, ground_truth=req.ground_truth)
