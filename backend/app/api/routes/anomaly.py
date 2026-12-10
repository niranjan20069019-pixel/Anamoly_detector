"""Anomaly events route handler.

Endpoint:
- GET /api/anomalies?run_id={run_id}  (paginated anomalies for a run)
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.api.deps import DbSession
from app.schemas.anomaly import AnomalyListResponse
from app.services import anomaly_service

router = APIRouter(tags=["anomalies"])


@router.get(
    "/anomalies",
    response_model=AnomalyListResponse,
    summary="List anomaly events for an analysis run",
)
async def list_anomalies(
    db: DbSession,
    run_id: int = Query(..., gt=0, description="Analysis run ID."),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
):
    """Return paginated anomaly events for the given analysis run."""
    items, total = await anomaly_service.list_anomalies(
        db, run_id=run_id, page=page, page_size=page_size
    )
    return AnomalyListResponse(
        run_id=run_id,
        items=items,
        total=total,
    )
