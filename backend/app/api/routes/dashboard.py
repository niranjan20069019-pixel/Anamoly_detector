"""Dashboard route handler.

Endpoint:
- GET /api/dashboard/stats  (aggregates for the dashboard)
"""

from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import DbSession
from app.services import dashboard_service

router = APIRouter(tags=["dashboard"])


@router.get(
    "/dashboard/stats",
    summary="Dashboard statistics",
)
async def dashboard_stats(db: DbSession):
    """Return aggregate statistics for the dashboard."""
    return await dashboard_service.get_stats(db)
