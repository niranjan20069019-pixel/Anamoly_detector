"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health", summary="Health check")
async def health():
    """Return service health status."""
    return {"status": "ok", "service": "time-series-anomaly-detector"}
