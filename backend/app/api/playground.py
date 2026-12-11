"""Reasoning playground solver endpoint."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from backend.app.schemas.phase4 import PlaygroundSolveRequest, PlaygroundSolveResponse
from backend.app.services.playground_service import solve_math_question

router = APIRouter(prefix="/playground", tags=["playground"])


@router.post("/solve", response_model=PlaygroundSolveResponse)
async def playground_solve(req: PlaygroundSolveRequest):
    result = await solve_math_question(
        question=req.question,
        ground_truth=req.ground_truth,
        use_demo_mode=req.use_demo_mode,
    )
    if result["source"] == "unavailable":
        return JSONResponse(status_code=503, content=result)
    return result
