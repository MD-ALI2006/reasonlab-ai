"""Generate downloadable JSON or Markdown reports from real Colab artifacts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from backend.app.services.artifact_service import (
    load_comparison_report,
    load_dataset_stats,
    load_sample_comparisons,
    load_training_logs,
)


def build_export_report() -> tuple[dict[str, Any] | None, str | None]:
    """Assemble a complete research report strictly from real imported artifacts."""
    logs, _ = load_training_logs()
    report, _ = load_comparison_report()
    stats, _ = load_dataset_stats()
    samples, _ = load_sample_comparisons()

    if logs is None and report is None:
        return None, "No real training or evaluation artifacts found in artifacts/ to generate a report."

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project": "ReasonLab AI – Reasoning Reinforcement Learning with GRPO",
        "manifest": logs.manifest.model_dump() if logs else None,
        "training_summary": logs.summary.model_dump() if logs else None,
        "dataset_statistics": stats.model_dump() if stats else None,
        "comparison_report": report.model_dump() if report else None,
        "representative_comparisons": [
            s.model_dump()
            for s in (samples.samples[:6] if samples else [])
        ],
    }
    return payload, None


def render_markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# ReasonLab AI – GRPO Experiment Report",
        f"Generated at: `{payload['generated_at']}`",
        "",
    ]
    if payload.get("manifest"):
        m = payload["manifest"]
        lines.extend([
            "## Training Manifest",
            f"- **Run ID**: `{m.get('run_id')}`",
            f"- **Base Model**: `{m.get('base_model')}`",
            f"- **Policy Model**: `{m.get('model_name')}`",
            f"- **GPU**: `{m.get('gpu_name')}` ({m.get('gpu_vram_gb')} GB)",
            f"- **Steps**: `{m.get('total_steps')}` | **Duration**: `{m.get('training_duration_seconds')}s`",
            "",
        ])
    if payload.get("comparison_report"):
        r = payload["comparison_report"]
        lines.extend([
            "## Base vs GRPO Evaluation Comparison",
            f"- **Questions**: {r['total_questions']}",
            f"- **Base Accuracy**: {r['base_accuracy'] * 100:.1f}%",
            f"- **GRPO Accuracy**: {r['grpo_accuracy'] * 100:.1f}% ({r['accuracy_improvement_pp']:+.2f} pp)",
            f"- **Format Compliance**: {r['base_format_compliance'] * 100:.1f}% -> {r['grpo_format_compliance'] * 100:.1f}% ({r['format_compliance_delta_pp']:+.2f} pp)",
            f"- **Verdict**: `{r['outcome_verdict']}` — {r['honest_explanation']}",
            "",
        ])
    return "\n".join(lines)
