"""Analysis run route handlers.

Endpoints:
- POST   /api/analysis/start               (start analysis — preferred)
- POST   /api/analysis/{dataset_id}/run    (legacy endpoint, kept for compat)
- GET    /api/analysis                     (list runs, paginated)
- GET    /api/analysis/{run_id}            (run detail + metrics)
- GET    /api/analysis/{run_id}/forecast   (forecast results for a completed run)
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

SUPPORTED_ALGORITHMS = [
    "auto",
    "ensemble",
    "lstm_autoencoder",
    "isolation_forest",
    "robust_zscore",
    "usad",
    "random_forest",
    "lstm_forecasting",
]


@router.post(
    "/analysis/start",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=AnalysisRunResponse,
    summary="Start an analysis run (preferred endpoint)",
)
async def start_analysis_new(
    db: DbSession,
    body: AnalysisRunCreate,
):
    """Start an analysis run via the new /api/analysis/start endpoint.

    Body: { dataset_id, algorithm, model_version_id? }
    """
    algorithm = body.algorithm or "ensemble"
    if algorithm not in SUPPORTED_ALGORITHMS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported algorithm '{algorithm}'. Supported: {SUPPORTED_ALGORITHMS}",
        )
    try:
        run = await analysis_service.start_analysis(
            db,
            dataset_id=body.dataset_id,
            model_version_id=body.model_version_id,
            algorithm=algorithm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return run


@router.post(
    "/analysis/{dataset_id}/run",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=AnalysisRunResponse,
    summary="Start an analysis run (legacy endpoint)",
)
async def run_analysis_legacy(
    db: DbSession,
    dataset_id: int = Path(..., gt=0),
    body: Optional[AnalysisRunCreate] = None,
):
    """Legacy start-analysis endpoint. Use POST /api/analysis/start instead."""
    algorithm = (body.algorithm if body else None) or "ensemble"
    model_version_id = body.model_version_id if body else None
    try:
        run = await analysis_service.start_analysis(
            db,
            dataset_id=dataset_id,
            model_version_id=model_version_id,
            algorithm=algorithm,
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
    dataset_id: Optional[int] = Query(None, gt=0,
                                      description="Filter runs by dataset."),
):
    from app.schemas.common import PaginationMeta

    items, total = await analysis_service.list_analysis_runs(
        db, page=page, page_size=page_size, dataset_id=dataset_id
    )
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
    run = await analysis_service.get_analysis_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Analysis run not found.")
    return run


@router.get(
    "/analysis/{run_id}/forecast",
    summary="Get forecast results for a completed LSTM Forecasting run",
)
async def get_forecast_results(db: DbSession, run_id: int = Path(..., gt=0)):
    """Return forecast data embedded in the run metrics for LSTM Forecasting runs."""
    run = await analysis_service.get_analysis_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Analysis run not found.")

    metrics = run.metrics or {}
    if metrics.get("algorithm") != "lstm_forecasting":
        raise HTTPException(
            status_code=400,
            detail=f"Run {run_id} used algorithm '{metrics.get('algorithm')}', not lstm_forecasting.",
        )

    return {
        "run_id": run_id,
        "feature_columns": metrics.get("feature_columns", []),
        "forecast_horizon": metrics.get("forecast_horizon"),
        "n_sequences": metrics.get("n_forecasts"),
        "metrics": metrics.get("forecast_metrics", {}),
        "forecasts": metrics.get("forecast_data", []),
        "residual_signal": metrics.get("residual_signal", {}),
    }


@router.get(
    "/analysis/{run_id}/status",
    summary="Get lightweight processing stage status for a run",
)
async def get_analysis_status(db: DbSession, run_id: int = Path(..., gt=0)):
    """Return the current processing stage and status.

    Intended for lightweight polling — returns only status/stage/timing,
    not the full metrics payload.
    """
    run = await analysis_service.get_analysis_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Analysis run not found.")

    timing = (run.metrics or {}).get("timing", {})
    return {
        "run_id": run_id,
        "status": run.status,
        "stage": run.stage,
        "anomaly_count": run.anomaly_count,
        "total_rows": run.total_rows,
        "duration_seconds": run.duration_seconds,
        "timing": timing,
        "model_selection": run.model_selection,
        "has_profile": run.profile_result is not None,
    }
