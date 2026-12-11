"""Lightweight SQLite storage for experiment history, training sessions, and evaluation records."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from backend.app.core.config import get_settings


def get_db_path() -> Path:
    return get_settings().artifacts_dir / "reasonlab.db"


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create SQLite tables if they do not exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS training_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                base_model TEXT NOT NULL,
                model_name TEXT NOT NULL,
                gpu_name TEXT,
                gpu_vram_gb REAL,
                total_steps INTEGER NOT NULL DEFAULT 0,
                initial_reward REAL,
                final_reward REAL,
                peak_reward REAL,
                final_loss REAL,
                training_duration_seconds REAL,
                source_type TEXT NOT NULL DEFAULT 'real_colab_training',
                manifest_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluation_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                evaluated_at TEXT NOT NULL,
                run_id TEXT,
                dataset_name TEXT NOT NULL,
                eval_split TEXT NOT NULL,
                total_questions INTEGER NOT NULL,
                base_accuracy REAL NOT NULL,
                grpo_accuracy REAL NOT NULL,
                accuracy_improvement_pp REAL NOT NULL,
                base_format_compliance REAL NOT NULL,
                grpo_format_compliance REAL NOT NULL,
                outcome_verdict TEXT NOT NULL,
                honest_explanation TEXT NOT NULL,
                UNIQUE(evaluated_at, base_accuracy, grpo_accuracy, total_questions)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS import_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                imported_at TEXT NOT NULL,
                files_json TEXT NOT NULL,
                notes TEXT
            )
            """
        )


def record_training_session(training_logs: dict[str, Any]) -> None:
    init_db()
    manifest = training_logs.get("manifest", {})
    summary = training_logs.get("summary", {})
    run_id = str(manifest.get("run_id") or f"run-{datetime.now(timezone.utc).isoformat()}")
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO training_sessions (
                run_id, created_at, base_model, model_name, gpu_name, gpu_vram_gb,
                total_steps, initial_reward, final_reward, peak_reward, final_loss,
                training_duration_seconds, source_type, manifest_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                str(manifest.get("created_at") or datetime.now(timezone.utc).isoformat()),
                str(manifest.get("base_model") or "unsloth/Qwen2.5-3B-Instruct"),
                str(manifest.get("model_name") or "Qwen2.5-3B-GRPO"),
                manifest.get("gpu_name"),
                manifest.get("gpu_vram_gb"),
                int(summary.get("total_steps") or manifest.get("total_steps") or 0),
                summary.get("initial_reward_mean"),
                summary.get("final_reward_mean"),
                summary.get("peak_reward_mean"),
                summary.get("final_loss"),
                manifest.get("training_duration_seconds"),
                str(training_logs.get("data_source") or "real_colab_training"),
                json.dumps(manifest),
            ),
        )


def record_evaluation_result(report: dict[str, Any], run_id: str | None = None) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO evaluation_records (
                evaluated_at, run_id, dataset_name, eval_split, total_questions,
                base_accuracy, grpo_accuracy, accuracy_improvement_pp,
                base_format_compliance, grpo_format_compliance,
                outcome_verdict, honest_explanation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(report.get("evaluated_at") or datetime.now(timezone.utc).isoformat()),
                run_id,
                str(report.get("dataset_name") or "openai/gsm8k"),
                str(report.get("eval_split") or "test"),
                int(report.get("total_questions") or 0),
                float(report.get("base_accuracy") or 0.0),
                float(report.get("grpo_accuracy") or 0.0),
                float(report.get("accuracy_improvement_pp") or 0.0),
                float(report.get("base_format_compliance") or 0.0),
                float(report.get("grpo_format_compliance") or 0.0),
                str(report.get("outcome_verdict") or "unknown"),
                str(report.get("honest_explanation") or ""),
            ),
        )


def record_import_event(saved_files: list[str], notes: str | None = None) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO import_events (imported_at, files_json, notes) VALUES (?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), json.dumps(saved_files), notes),
        )


def list_training_history() -> dict[str, Any]:
    init_db()
    with _connect() as conn:
        sessions = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM training_sessions ORDER BY created_at DESC, id DESC"
            ).fetchall()
        ]
        evaluations = [
            dict(row)
            for row in conn.execute(
                "SELECT * FROM evaluation_records ORDER BY evaluated_at DESC, id DESC"
            ).fetchall()
        ]
        imports = [
            {
                "id": row["id"],
                "imported_at": row["imported_at"],
                "files": json.loads(row["files_json"]),
                "notes": row["notes"],
            }
            for row in conn.execute(
                "SELECT * FROM import_events ORDER BY imported_at DESC, id DESC LIMIT 20"
            ).fetchall()
        ]
    return {
        "training_sessions": sessions,
        "evaluation_records": evaluations,
        "import_events": imports,
    }


def clear_db_history() -> None:
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM training_sessions")
        conn.execute("DELETE FROM evaluation_records")
        conn.execute("DELETE FROM import_events")
