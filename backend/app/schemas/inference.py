"""Pydantic schemas for model inference availability and live comparison."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class InferenceCompareRequest(BaseModel):
    question: str = Field(..., min_length=3)
    ground_truth: str | None = Field(default=None)


class InferenceStatusResponse(BaseModel):
    available: bool
    mode: str
    adapter_present: bool
    cuda_available: bool
    endpoint: str | None = None
    message: str


class InferenceCompareResponse(BaseModel):
    available: bool
    status: str
    message: str
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None
