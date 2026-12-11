"""Environment-driven settings and path resolution for ReasonLab AI."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseModel):
    app_name: str = "ReasonLab AI – Reasoning Reinforcement Learning with GRPO"
    app_version: str = "1.0.0"
    environment: str = Field(default_factory=lambda: os.environ.get("REASONLAB_ENV", "development"))
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ]
    )

    @property
    def artifacts_dir(self) -> Path:
        override = os.environ.get("REASONLAB_ARTIFACTS_DIR")
        path = Path(override) if override else (PROJECT_ROOT / "artifacts")
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def colab_inference_url(self) -> str | None:
        url = os.environ.get("REASONLAB_COLAB_INFERENCE_URL", "").strip()
        return url or None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
