"""Pydantic schemas for API requests and responses."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field, validator

try:
    from ..config import get_settings
except ImportError:
    from config import get_settings  # type: ignore


class ClassificationOptions(BaseModel):
    include_methodology: bool = True
    top_k_subfields: int = Field(default=5, ge=1, le=40)


class ClassificationRequest(BaseModel):
    title: Optional[str] = None
    abstract: str
    options: ClassificationOptions = Field(default_factory=ClassificationOptions)

    @validator("abstract")
    def validate_abstract(cls, value: str) -> str:
        settings = get_settings()
        cleaned = value.strip()
        if len(cleaned) < settings.min_abstract_length:
            raise ValueError(
                f"Abstract must be at least {settings.min_abstract_length} characters long"
            )
        if len(cleaned) > settings.max_abstract_length:
            raise ValueError(
                f"Abstract must be under {settings.max_abstract_length} characters"
            )
        return cleaned


class ProbabilityItem(BaseModel):
    name: str
    confidence: float


class DisciplineResult(BaseModel):
    prediction: str
    confidence: float
    top_3: List[ProbabilityItem]


class SubfieldResult(BaseModel):
    name: str
    confidence: float
    threshold: float
    above_threshold: bool


class MethodologyResult(BaseModel):
    category: str
    confidence: float
    justification: str
    analysis_steps: Dict[str, str] = Field(default_factory=dict)
    provider: Optional[str] = None
    model: Optional[str] = None


class ClassificationResponse(BaseModel):
    discipline: DisciplineResult
    subfields: List[SubfieldResult]
    methodology: Optional[MethodologyResult] = None
    processing_time: float
    time_discipline: float
    time_subfield: float
    time_methodology: float


__all__ = [
    "ClassificationRequest",
    "ClassificationResponse",
    "ClassificationOptions",
    "DisciplineResult",
    "SubfieldResult",
    "MethodologyResult",
]
