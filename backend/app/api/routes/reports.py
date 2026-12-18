"""Reports route handler.

Endpoints:
- GET /api/reports/{run_id}/anomalies   — CSV of anomaly events
- GET /api/reports/{run_id}/summary     — JSON summary report
- GET /api/reports/{run_id}/models      — CSV of per-model metrics
"""

from __future__ import annotations

import csv
import io
import json

from fastapi import APIRouter, HTTPException, Path, Query
from fastapi.responses import Response, StreamingResponse

from app.api.deps import DbSession
from app.models.database import AnalysisRun, AnomalyEvent, Dataset
from sqlalchemy import select

router = APIRouter(tags=["reports"])


@router.get(
    "/reports/{run_id}/anomalies",
    summary="Download anomaly events as CSV",
)
async def download_anomalies_csv(
    db: DbSession,
    run_id: int = Path(..., gt=0),
):
    """Stream anomaly events for a run as a CSV file."""
    run = await db.get(AnalysisRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Analysis run not found.")

    q = (
        select(AnomalyEvent)
        .where(AnomalyEvent.analysis_run_id == run_id)
        .order_by(AnomalyEvent.timestamp.asc())
    )
    rows = (await db.execute(q)).scalars().all()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "id", "timestamp", "anomaly_score", "threshold",
        "severity", "category", "model_name", "sensor",
        "explanation", "is_sensor_fault", "feature_values",
    ])
    for r in rows:
        writer.writerow([
            r.id,
            r.timestamp.isoformat(),
            round(r.anomaly_score, 6),
            round(r.threshold, 6),
            r.severity,
            r.category,
            r.model_name or "",
            r.sensor or "",
            r.explanation or "",
            int(r.is_sensor_fault),
            json.dumps(r.feature_values) if r.feature_values else "",
        ])

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename=anomalies_run_{run_id}.csv"
        },
    )


@router.get(
    "/reports/{run_id}/summary",
    summary="Download analysis summary as JSON",
)
async def download_summary_json(
    db: DbSession,
    run_id: int = Path(..., gt=0),
):
    """Return a JSON summary report for a completed analysis run."""
    run = await db.get(AnalysisRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Analysis run not found.")

    dataset = await db.get(Dataset, run.dataset_id)

    # Severity distribution
    q = (
        select(AnomalyEvent)
        .where(AnomalyEvent.analysis_run_id == run_id)
    )
    events = (await db.execute(q)).scalars().all()

    severity_dist: dict[str, int] = {}
    category_dist: dict[str, int] = {}
    model_dist: dict[str, int] = {}
    for ev in events:
        severity_dist[ev.severity] = severity_dist.get(ev.severity, 0) + 1
        category_dist[ev.category] = category_dist.get(ev.category, 0) + 1
        m = ev.model_name or "unknown"
        model_dist[m] = model_dist.get(m, 0) + 1

    summary = {
        "run_id": run_id,
        "dataset": {
            "id": dataset.id if dataset else None,
            "filename": dataset.filename if dataset else "unknown",
            "row_count": dataset.row_count if dataset else 0,
        },
        "status": run.status,
        "total_rows": run.total_rows,
        "anomaly_count": run.anomaly_count,
        "normal_count": run.total_rows - run.anomaly_count,
        "duration_seconds": run.duration_seconds,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
        "severity_distribution": severity_dist,
        "category_distribution": category_dist,
        "model_distribution": model_dist,
        "metrics": run.metrics,
    }

    return Response(
        content=json.dumps(summary, indent=2),
        media_type="application/json",
        headers={
            "Content-Disposition": f"attachment; filename=summary_run_{run_id}.json"
        },
    )


@router.get(
    "/reports/{run_id}/models",
    summary="Download per-model metrics as CSV",
)
async def download_model_metrics_csv(
    db: DbSession,
    run_id: int = Path(..., gt=0),
):
    """Return per-model metrics as a CSV for a completed analysis run."""
    run = await db.get(AnalysisRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Analysis run not found.")

    metrics = run.metrics or {}
    model_results = metrics.get("model_results", {})

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "model", "n_anomalies", "threshold",
        "precision", "recall", "f1_score",
        "runtime_seconds", "available",
    ])

    if model_results:
        for model_name, result in model_results.items():
            eval_m = result.get("evaluation", {}) or {}
            writer.writerow([
                model_name,
                result.get("n_anomalies", ""),
                result.get("threshold", ""),
                eval_m.get("precision", "N/A"),
                eval_m.get("recall", "N/A"),
                eval_m.get("f1_score", "N/A"),
                result.get("inference_time_seconds", ""),
                result.get("available", True),
            ])
    else:
        # Single-model run
        eval_m = metrics.get("evaluation", {}) or {}
        writer.writerow([
            metrics.get("algorithm", "unknown"),
            metrics.get("n_anomalies", ""),
            metrics.get("threshold", ""),
            eval_m.get("precision", "N/A"),
            eval_m.get("recall", "N/A"),
            eval_m.get("f1_score", "N/A"),
            metrics.get("inference_time_seconds", ""),
            True,
        ])

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename=model_metrics_run_{run_id}.csv"
        },
    )
