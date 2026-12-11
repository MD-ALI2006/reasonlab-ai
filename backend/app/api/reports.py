"""Downloadable experiment report endpoint."""

from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, Query
from fastapi.responses import Response

from backend.app.core.exceptions import AppError
from backend.app.services.report_service import build_export_report, render_markdown_report

router = APIRouter(prefix="/reports", tags=["reports"])


@router.get("/download")
async def download_report(format: Literal["json", "markdown"] = Query("json")):
    payload, err = build_export_report()
    if payload is None:
        raise AppError(err or "No report data available.", status_code=404, code="report_unavailable")

    if format == "markdown":
        md = render_markdown_report(payload)
        return Response(
            content=md,
            media_type="text/markdown",
            headers={"Content-Disposition": 'attachment; filename="reasonlab_grpo_report.md"'},
        )

    return Response(
        content=json.dumps(payload, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="reasonlab_grpo_report.json"'},
    )
