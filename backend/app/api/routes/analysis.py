"""Analysis run route handlers.

Endpoints:
- POST   /api/analysis/{dataset_id}/run   (start background analysis)
- GET    /api/analysis                     (list runs, paginated)
- GET    /api/analysis/{run_id}            (run detail + metrics)

Business logic delegated to app.services.analysis_service.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Path, Query, status

from app.api.deps import DbSession
from app.schemas.analysis import (
    AnalysisListItem,
    AnalysisRunCreate,
    AnalysisRunDetail,
    AnalysisRunResponse,
)
from app.services import analysis_service

router = APIRouter(tags=["analysis"])


@router.post(
    "/analysis/{dataset_id}/run",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=AnalysisRunResponse,
    summary="Start an analysis run for a dataset",
)
async def run_analysis(
    db: DbSession,
    dataset_id: int = Path(..., gt=0, description="ID of the dataset to analyze."),
    body: Optional[AnalysisRunCreate] = None,
):
    """Queue an analysis run in the background and return immediately.

    The run is processed asynchronously; poll GET /api/analysis/{run_id}
    for status and results.
    """
    model_version_id = body.model_version_id if body else None
    algorithm = body.algorithm if body else "lstm_autoencoder"
    try:
        run = await analysis_service.start_analysis(
            db, dataset_id=dataset_id, model_version_id=model_version_id, algorithm=algorithm
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return run


@router.get(
    "/analysis",
    response_model=dict,
    summary="List analysis runs (paginated)",
)
async def list_analysis(
    db: DbSession,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
):
    """Return a paginated list of analysis runs."""
    from app.schemas.common import PaginationMeta

    items, total = await analysis_service.list_analysis_runs(db, page=page, page_size=page_size)
    total_pages = (total + page_size - 1) // page_size if page_size else 0
    return {
        "items": [AnalysisListItem.model_validate(i).model_dump() for i in items],
        "pagination": PaginationMeta(
            page=page, page_size=page_size, total=total, total_pages=total_pages
        ).model_dump(),
    }


@router.get(
    "/analysis/{run_id}",
    response_model=AnalysisRunDetail,
    summary="Get analysis run detail with metrics",
)
async def get_analysis_run(db: DbSession, run_id: int = Path(..., gt=0)):
    """Return a single analysis run with its metrics."""
    run = await analysis_service.get_analysis_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Analysis run not found.")
    return run
