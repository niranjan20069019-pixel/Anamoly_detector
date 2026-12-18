"""Visualization route handlers (intelligent chart engine).

Endpoints:
- GET /api/datasets/{dataset_id}/visualization — dataset chart payload with
  recommended chart type, sensor statistics, scale analysis, quality notes,
  downsampled series, and the dataset's analysis runs.
- GET /api/analysis/{run_id}/scores — run overlay payload: anomaly events
  aligned to dataset rows plus the persisted anomaly score series and the
  model decision threshold.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Path, Query

from app.api.deps import DbSession
from app.schemas.chart import DatasetVisualization, RunVisualization
from app.services import chart_service

router = APIRouter(tags=["charts"])


@router.get(
    "/datasets/{dataset_id}/visualization",
    response_model=DatasetVisualization,
    summary="Intelligent visualization payload for a dataset",
)
async def get_dataset_visualization(
    db: DbSession,
    dataset_id: int = Path(..., gt=0),
    max_points: int = Query(1500, ge=100, le=5000,
                            description="Render budget for downsampled series points."),
):
    """Return everything the chart explorer needs for one dataset.

    Includes the recommended chart type and the reason it fits the data.
    """
    try:
        return await chart_service.get_dataset_visualization(
            db, dataset_id, max_points=max_points
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except OSError as exc:
        raise HTTPException(status_code=410, detail=f"Dataset file unavailable: {exc}")


@router.get(
    "/analysis/{run_id}/scores",
    response_model=RunVisualization,
    summary="Anomaly scores and aligned events for a run",
)
async def get_run_visualization(
    db: DbSession,
    run_id: int = Path(..., gt=0),
):
    """Return the run's score series, decision threshold, and anomaly events
    aligned to dataset rows, for chart overlays."""
    try:
        return await chart_service.get_run_visualization(db, run_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
