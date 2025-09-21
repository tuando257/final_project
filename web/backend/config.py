"""Configuration helpers for the backend service."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR.parent


def torch_cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


class Settings(BaseSettings):
    """Runtime configuration for the FastAPI backend."""

    # Model paths
    discipline_model_path: Path = Field(default_factory=lambda: BASE_DIR / "model" / "bert_model_dis")
    subfield_model_path: Path = Field(default_factory=lambda: BASE_DIR / "model" / "bert_model_subfield")
    thresholds_path: Path = Field(default_factory=lambda: BASE_DIR / "model" / "optimal_thresholds.json")

    # API behaviour
    min_abstract_length: int = 50
    max_abstract_length: int = 5000
    request_timeout_seconds: int = 30

    # Model execution
    model_device: str = Field(default="cuda" if torch_cuda_available() else "cpu")

    # Methodology classification
    methodology_provider: str = "openai"
    methodology_model: str | None = None

    # CORS
    allowed_origins: List[str] = Field(default_factory=lambda: ["http://localhost:5173"])

    class Config:
        env_prefix = "ARC_"
        case_sensitive = False

    @field_validator("discipline_model_path", "subfield_model_path", "thresholds_path", mode="before")
    def _resolve_relative_path(cls, value):
        if isinstance(value, Path) and value.is_absolute():
            return value

        text = str(value)
        if text.startswith("@web/"):
            return WEB_DIR / text[len("@web/"):]
        if text.startswith("@backend/"):
            return BASE_DIR / text[len("@backend/"):]

        path = Path(text)
        if path.is_absolute():
            return path
        return BASE_DIR / path


@lru_cache()
def get_settings() -> Settings:
    """Return cached application settings."""

    return Settings()


__all__ = ["Settings", "get_settings"]
