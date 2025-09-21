"""FastAPI entrypoint for ArXiv CS classification backend."""

from __future__ import annotations

import logging
import time
from typing import Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

if __package__ in (None, ""):
    # Allow running `python main.py` from the backend directory for quick testing.
    import sys
    from pathlib import Path

    CURRENT_DIR = Path(__file__).resolve().parent
    if str(CURRENT_DIR) not in sys.path:
        sys.path.insert(0, str(CURRENT_DIR))

    from api.routes import router as api_router  # type: ignore
    from config import get_settings  # type: ignore
    from services.bert_classifier import get_bert_service  # type: ignore
else:
    from .api.routes import router as api_router
    from .config import get_settings
    from .services.bert_classifier import get_bert_service

logger = logging.getLogger(__name__)

settings = get_settings()

app = FastAPI(
    title="ArXiv CS Paper Classifier API",
    version="0.1.0",
    description="API for multi-layer classification of ArXiv Computer Science papers",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    """Warm up services when the API starts."""
    start = time.perf_counter()
    try:
        get_bert_service()
    except Exception as exc:  # pragma: no cover - logged and re-raised for visibility
        logger.exception("Failed to load BERT classifier during startup")
        raise
    elapsed = time.perf_counter() - start
    logger.info("Backend startup completed in %.2fs", elapsed)


@app.get("/api/health", response_model=Dict[str, str])
async def healthcheck() -> Dict[str, str]:
    """Simple health endpoint for monitoring."""
    try:
        get_bert_service()
    except Exception as exc:
        logger.error("Model unavailable: %s", exc)
        raise HTTPException(status_code=503, detail="Model not loaded") from exc
    return {"status": "ok"}


app.include_router(api_router, prefix="/api")


__all__ = ["app"]
