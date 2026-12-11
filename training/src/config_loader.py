"""Single-file YAML configuration loader for ReasonLab AI GRPO training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "grpo_qwen25_3b_t4.yaml"


def load_training_config(config_path: str | Path | None = None, mode_override: str | None = None) -> dict[str, Any]:
    """Load YAML training configuration and resolve the active profile (smoke_test or full)."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    run_mode = mode_override or raw.get("run_mode", "smoke_test")
    profiles = raw.get("profiles", {})
    if run_mode not in profiles:
        raise ValueError(f"Unknown run_mode '{run_mode}'. Expected one of {list(profiles.keys())}.")

    resolved = dict(raw)
    resolved["run_mode"] = run_mode
    resolved["active_profile"] = dict(profiles[run_mode])
    return resolved
