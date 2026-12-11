"""Loads, validates, and stores real Google Colab training & evaluation artifacts with SQLite sync."""

from __future__ import annotations

import csv
import io
import json
import logging
import zipfile
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from backend.app.core.config import get_settings
from backend.app.core.exceptions import AppError
from backend.app.schemas.artifacts import (
    ComparisonReportArtifact,
    ModelEvaluationResults,
    SampleComparisonsArtifact,
    TrainingLogsArtifact,
)
from backend.app.schemas.phase4 import DatasetStatsSchema
from backend.app.services.storage_service import (
    clear_db_history,
    record_evaluation_result,
    record_import_event,
    record_training_session,
)

logger = logging.getLogger("reasonlab.artifacts")

TRAINING_LOGS_FILE = "training_logs.json"
TRAINING_LOGS_CSV_FILE = "training_logs.csv"
DATASET_STATS_FILE = "dataset_stats.json"
BASE_RESULTS_FILE = "base_model_results.json"
GRPO_RESULTS_FILE = "grpo_model_results.json"
COMPARISON_REPORT_FILE = "comparison_report.json"
SAMPLE_COMPARISONS_FILE = "sample_comparisons.json"
LORA_ADAPTER_DIR = "lora_adapter"

VALIDATED_JSON_SCHEMAS = {
    TRAINING_LOGS_FILE: TrainingLogsArtifact,
    DATASET_STATS_FILE: DatasetStatsSchema,
    BASE_RESULTS_FILE: ModelEvaluationResults,
    GRPO_RESULTS_FILE: ModelEvaluationResults,
    COMPARISON_REPORT_FILE: ComparisonReportArtifact,
    SAMPLE_COMPARISONS_FILE: SampleComparisonsArtifact,
}


def _read_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.exists():
        return None, None
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as exc:
        return None, f"Failed to parse {path.name}: {exc}"


def _validate_artifact(path: Path, model_cls: type) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, f"Missing {path.name}. Run the Google Colab GRPO notebook to generate it."
    raw, err = _read_json(path)
    if err:
        return None, err
    try:
        return model_cls.model_validate(raw), None
    except ValidationError as exc:
        return None, f"Invalid {path.name} schema: {exc.errors()[0]['msg']}"


def validate_training_logs_csv(content: bytes) -> int:
    """Validate that training_logs.csv is valid UTF-8 CSV with step & reward_mean columns."""
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AppError(f"Invalid UTF-8 encoding in {TRAINING_LOGS_CSV_FILE}: {exc}", status_code=400) from exc

    reader = csv.DictReader(io.StringIO(text))
    fieldnames = set(reader.fieldnames or [])
    if "step" not in fieldnames or "reward_mean" not in fieldnames:
        raise AppError(
            f"Invalid {TRAINING_LOGS_CSV_FILE}: header must contain 'step' and 'reward_mean'.",
            status_code=400,
        )
    row_count = 0
    for row in reader:
        try:
            int(str(row["step"]).strip())
        except (ValueError, TypeError) as exc:
            raise AppError(f"Invalid step value in {TRAINING_LOGS_CSV_FILE}: {row.get('step')}", status_code=400) from exc
        row_count += 1
    if row_count == 0:
        raise AppError(f"Empty {TRAINING_LOGS_CSV_FILE}: must contain at least one logged step.", status_code=400)
    return row_count


def get_artifact_status() -> dict[str, Any]:
    artifacts_dir = get_settings().artifacts_dir
    lora_dir = artifacts_dir / LORA_ADAPTER_DIR

    errors: list[str] = []
    manifest: dict[str, Any] | None = None
    files_status: dict[str, bool] = {}

    for fname, schema_cls in VALIDATED_JSON_SCHEMAS.items():
        fpath = artifacts_dir / fname
        if not fpath.is_file():
            files_status[fname.replace(".json", "")] = False
            continue
        parsed, err = _validate_artifact(fpath, schema_cls)
        if err:
            errors.append(err)
            files_status[fname.replace(".json", "")] = False
        else:
            files_status[fname.replace(".json", "")] = True
            if fname == TRAINING_LOGS_FILE and parsed is not None:
                manifest = parsed.manifest.model_dump()

    csv_path = artifacts_dir / TRAINING_LOGS_CSV_FILE
    files_status["training_logs_csv"] = csv_path.is_file()
    files_status["lora_adapter"] = lora_dir.is_dir() and any(lora_dir.iterdir())
    training_completed = bool(files_status.get("training_logs") and files_status.get("comparison_report"))

    return {
        "artifacts_dir": str(artifacts_dir),
        "training_completed": training_completed,
        "files": files_status,
        "manifest": manifest,
        "validation_errors": errors,
    }


def load_training_logs() -> tuple[TrainingLogsArtifact | None, str | None]:
    return _validate_artifact(get_settings().artifacts_dir / TRAINING_LOGS_FILE, TrainingLogsArtifact)


def load_dataset_stats() -> tuple[DatasetStatsSchema | None, str | None]:
    return _validate_artifact(get_settings().artifacts_dir / DATASET_STATS_FILE, DatasetStatsSchema)


def load_base_results() -> tuple[ModelEvaluationResults | None, str | None]:
    return _validate_artifact(get_settings().artifacts_dir / BASE_RESULTS_FILE, ModelEvaluationResults)


def load_grpo_results() -> tuple[ModelEvaluationResults | None, str | None]:
    return _validate_artifact(get_settings().artifacts_dir / GRPO_RESULTS_FILE, ModelEvaluationResults)


def load_comparison_report() -> tuple[ComparisonReportArtifact | None, str | None]:
    return _validate_artifact(get_settings().artifacts_dir / COMPARISON_REPORT_FILE, ComparisonReportArtifact)


def load_sample_comparisons() -> tuple[SampleComparisonsArtifact | None, str | None]:
    return _validate_artifact(get_settings().artifacts_dir / SAMPLE_COMPARISONS_FILE, SampleComparisonsArtifact)


def _sync_imported_files_to_db(saved_files: list[str]) -> None:
    logs, _ = load_training_logs()
    run_id = None
    if logs is not None:
        record_training_session(logs.model_dump())
        run_id = logs.manifest.run_id
    report, _ = load_comparison_report()
    if report is not None:
        record_evaluation_result(report.model_dump(), run_id=run_id)
    record_import_event(saved_files)


def save_uploaded_artifact_file(filename: str, content: bytes) -> dict[str, Any]:
    artifacts_dir = get_settings().artifacts_dir
    lower_name = Path(filename).name.lower()

    if lower_name.endswith(".zip"):
        saved: list[str] = []
        validated_targets: list[tuple[Path, bytes, str]] = []
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    rel = Path(member.filename)
                    if rel.name in {".gitkeep", "README.md"} or rel.suffix.lower() == ".db":
                        continue
                    if rel.is_absolute() or ".." in rel.parts:
                        raise AppError(f"Unsafe path in archive: {member.filename}", status_code=400)
                    target = (artifacts_dir / rel).resolve()
                    if not str(target).startswith(str(artifacts_dir.resolve())):
                        raise AppError(f"Unsafe target path in archive: {member.filename}", status_code=400)
                    data = zf.read(member.filename)
                    if rel.name in VALIDATED_JSON_SCHEMAS:
                        try:
                            VALIDATED_JSON_SCHEMAS[rel.name].model_validate_json(data)
                        except ValidationError as exc:
                            raise AppError(
                                f"Schema validation failed for '{rel.name}' in archive: {exc.errors()[0]['msg']}",
                                status_code=400,
                            ) from exc
                    elif rel.name == TRAINING_LOGS_CSV_FILE:
                        validate_training_logs_csv(data)
                    validated_targets.append((target, data, str(rel)))
        except zipfile.BadZipFile as exc:
            raise AppError(f"Invalid zip file '{filename}': {exc}", status_code=400) from exc

        for target, data, rel_str in validated_targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            saved.append(rel_str)

        _sync_imported_files_to_db(saved)
        logger.info("Imported %d files from Colab zip bundle '%s'", len(saved), filename)
        return {"saved_files": saved}

    if lower_name == TRAINING_LOGS_CSV_FILE:
        validate_training_logs_csv(content)
        (artifacts_dir / lower_name).write_bytes(content)
        _sync_imported_files_to_db([lower_name])
        return {"saved_files": [lower_name]}

    if lower_name not in VALIDATED_JSON_SCHEMAS:
        raise AppError(
            f"Unsupported file '{filename}'. Expected one of {list(VALIDATED_JSON_SCHEMAS.keys())}, training_logs.csv, or a .zip bundle.",
            status_code=400,
        )
    try:
        VALIDATED_JSON_SCHEMAS[lower_name].model_validate_json(content)
    except ValidationError as exc:
        raise AppError(f"Schema validation failed for '{filename}': {exc.errors()[0]['msg']}", status_code=400) from exc

    (artifacts_dir / lower_name).write_bytes(content)
    _sync_imported_files_to_db([lower_name])
    logger.info("Imported Colab artifact '%s'", lower_name)
    return {"saved_files": [lower_name]}


def reset_artifacts() -> list[str]:
    artifacts_dir = get_settings().artifacts_dir
    removed: list[str] = []
    for name in (*VALIDATED_JSON_SCHEMAS.keys(), TRAINING_LOGS_CSV_FILE):
        path = artifacts_dir / name
        if path.is_file():
            path.unlink()
            removed.append(name)
    clear_db_history()
    return removed
