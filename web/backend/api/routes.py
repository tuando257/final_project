"""API route definitions for the classification backend."""

from __future__ import annotations

import time
from typing import Optional

from fastapi import APIRouter, HTTPException

try:
    from ..services.bert_classifier import BertClassifierError, get_bert_service
    from ..services.methodology_service import (
        MethodologyServiceUnavailable,
        get_methodology_service,
    )
    from .schemas import (
        ClassificationRequest,
        ClassificationResponse,
        MethodologyResult,
        SubfieldResult,
    )
except ImportError:
    # Support running without package context (e.g., `python main.py`).
    from services.bert_classifier import BertClassifierError, get_bert_service  # type: ignore
    from services.methodology_service import (  # type: ignore
        MethodologyServiceUnavailable,
        get_methodology_service,
    )
    from api.schemas import (  # type: ignore
        ClassificationRequest,
        ClassificationResponse,
        MethodologyResult,
        SubfieldResult,
    )

router = APIRouter()


@router.post("/classify", response_model=ClassificationResponse)
async def classify(request: ClassificationRequest) -> ClassificationResponse:
    """Classify an abstract into discipline, subfield, and optionally methodology."""
    start_time = time.perf_counter()

    try:
        bert_service = get_bert_service()
        bert_result = bert_service.classify(
            title=request.title or "",
            abstract=request.abstract,
            top_k=request.options.top_k_subfields,
        )
    except BertClassifierError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    timings = bert_result.get("timings", {})
    time_discipline = float(timings.get("time_discipline", 0.0))
    time_subfield = float(timings.get("time_subfield", 0.0))

    methodology_payload: Optional[MethodologyResult] = None
    time_methodology = 0.0
    if request.options.include_methodology:
        method_start = time.perf_counter()
        try:
            methodology_service = get_methodology_service()
            methodology_payload = MethodologyResult(**methodology_service.classify(
                title=request.title or "",
                abstract=request.abstract,
            ))
            time_methodology = time.perf_counter() - method_start
        except MethodologyServiceUnavailable as exc:
            time_methodology = time.perf_counter() - method_start
            methodology_payload = MethodologyResult(
                category="unavailable",
                confidence=0.0,
                justification=str(exc),
                analysis_steps={},
                provider=None,
                model=None,
            )
        except Exception as exc:
            time_methodology = time.perf_counter() - method_start
            raise HTTPException(status_code=502, detail=f"Methodology classification failed: {exc}") from exc

    processing_time = time.perf_counter() - start_time

    return ClassificationResponse(
        discipline=bert_result["discipline"],
        subfields=[SubfieldResult(**item) for item in bert_result["subfields"]],
        methodology=methodology_payload,
        processing_time=processing_time,
        time_discipline=time_discipline,
        time_subfield=time_subfield,
        time_methodology=time_methodology,
    )


__all__ = ["router"]
