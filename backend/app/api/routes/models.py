"""Model version and model status route handlers.

Endpoints:
- GET /api/models                  — list registered model versions
- GET /api/models/{model_id}       — model version detail
- GET /api/models/status           — availability of all 6 models
- GET /api/models/metrics          — aggregated metrics across runs
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Path as FPath

from app.api.deps import DbSession
from app.core.config import settings
from app.schemas.model import ModelVersionOut, ModelVersionSummary
from app.services import model_service

router = APIRouter(tags=["models"])

# ---------------------------------------------------------------------------
# Known models and their expected artifact paths (relative to MODEL_DIR)
# ---------------------------------------------------------------------------
_ARTIFACT_SPECS = {
    "robust_zscore": {
        "description": "Statistical anomaly detection using median and MAD.",
        "type": "statistical",
        "requires_labels": False,
        "artifacts": ["robust_zscore_baseline.json"],
    },
    "isolation_forest": {
        "description": "Unsupervised tree-based anomaly isolation.",
        "type": "unsupervised",
        "requires_labels": False,
        "artifacts": ["isolation_forest.joblib"],
    },
    "lstm_autoencoder": {
        "description": "Temporal reconstruction-based anomaly detection.",
        "type": "deep_learning",
        "requires_labels": False,
        "artifacts": ["lstm_autoencoder.pt", "metadata.json"],
    },
    "usad": {
        "description": "Adversarial multivariate anomaly detection (KDD 2020).",
        "type": "deep_learning",
        "requires_labels": False,
        "artifacts": ["usad_model.pth", "usad_metadata.json"],
    },
    "random_forest": {
        "description": "Supervised anomaly classification — requires labelled data.",
        "type": "supervised",
        "requires_labels": True,
        "artifacts": ["random_forest/random_forest_model.joblib", "random_forest/rf_metadata.json"],
    },
    "lstm_forecasting": {
        "description": "Multivariate LSTM future sensor value prediction.",
        "type": "forecasting",
        "requires_labels": False,
        "artifacts": ["lstm_forecasting/lstm_forecaster.pth", "lstm_forecasting/forecast_metadata.json"],
    },
}


def _check_model_artifacts(model_name: str, model_dir: str) -> dict:
    """Check whether a model's artifacts exist on disk."""
    spec = _ARTIFACT_SPECS.get(model_name)
    if spec is None:
        return {"available": False, "reason": "Unknown model"}

    missing = []
    found = []
    for artifact in spec["artifacts"]:
        path = os.path.join(model_dir, artifact)
        if os.path.exists(path):
            found.append(artifact)
        else:
            missing.append(artifact)

    trained = len(missing) == 0
    return {
        "model_name": model_name,
        "description": spec["description"],
        "type": spec["type"],
        "requires_labels": spec["requires_labels"],
        "trained": trained,
        "available": trained,
        "artifacts_found": found,
        "artifacts_missing": missing,
        "artifact_dir": model_dir,
        "status": "ready" if trained else ("unavailable_no_labels" if spec["requires_labels"] else "not_trained"),
        "status_message": (
            "Model trained and ready."
            if trained
            else (
                "Model requires labelled data (is_anomaly column). Will train when labels are available."
                if spec["requires_labels"]
                else "Model not yet trained. Will be trained automatically on first analysis run."
            )
        ),
    }


@router.get(
    "/models/status",
    summary="Availability and training status of all 6 models",
)
async def get_models_status():
    """Return the training status and artifact availability of all six models.

    Models are trained on demand during analysis runs. This endpoint tells you
    which models are already trained (artifacts on disk) and which will be
    trained fresh when an analysis run starts.
    """
    model_dir = settings.model_dir
    statuses = {}
    for model_name in _ARTIFACT_SPECS:
        statuses[model_name] = _check_model_artifacts(model_name, model_dir)

    trained_count = sum(1 for s in statuses.values() if s["trained"])
    available_count = sum(1 for s in statuses.values() if s["available"])

    return {
        "model_dir": model_dir,
        "total_models": len(_ARTIFACT_SPECS),
        "trained_models": trained_count,
        "available_models": available_count,
        "models": statuses,
        "ensemble_ready": available_count >= 2,
        "ensemble_message": (
            f"Ensemble ready with {available_count} pre-trained models."
            if available_count >= 2
            else "Ensemble will auto-train all models on first run."
        ),
    }


@router.get(
    "/models/metrics",
    summary="Aggregated metrics from recent analysis runs",
)
async def get_models_metrics(db: DbSession):
    """Return aggregated model performance metrics from completed analysis runs."""
    from sqlalchemy import select
    from app.models.database import AnalysisRun, ModelVersion

    q = (
        select(AnalysisRun, ModelVersion.model_name.label("model_name"))
        .outerjoin(ModelVersion, AnalysisRun.model_version_id == ModelVersion.id)
        .where(AnalysisRun.status == "completed")
        .order_by(AnalysisRun.completed_at.desc())
        .limit(50)
    )
    rows = (await db.execute(q)).all()

    model_stats: dict[str, dict] = {}
    for row in rows:
        run = row.AnalysisRun
        name = row.model_name or (run.metrics or {}).get("algorithm", "unknown")
        metrics = run.metrics or {}

        if name not in model_stats:
            model_stats[name] = {
                "model_name": name,
                "run_count": 0,
                "total_anomalies": 0,
                "avg_duration_seconds": 0.0,
                "precision_values": [],
                "recall_values": [],
                "f1_values": [],
                "latest_run_id": None,
                "latest_threshold": None,
            }

        s = model_stats[name]
        s["run_count"] += 1
        s["total_anomalies"] += run.anomaly_count
        if run.duration_seconds:
            prev_avg = s["avg_duration_seconds"]
            s["avg_duration_seconds"] = (
                (prev_avg * (s["run_count"] - 1) + run.duration_seconds) / s["run_count"]
            )
        s["latest_run_id"] = run.id
        s["latest_threshold"] = metrics.get("threshold")

        eval_m = metrics.get("evaluation", {}) or {}
        if eval_m.get("precision") is not None:
            s["precision_values"].append(eval_m["precision"])
        if eval_m.get("recall") is not None:
            s["recall_values"].append(eval_m["recall"])
        if eval_m.get("f1_score") is not None:
            s["f1_values"].append(eval_m["f1_score"])

    # Summarize
    summary = []
    for name, s in model_stats.items():
        summary.append({
            "model_name": name,
            "run_count": s["run_count"],
            "total_anomalies_detected": s["total_anomalies"],
            "avg_duration_seconds": round(s["avg_duration_seconds"], 3),
            "latest_run_id": s["latest_run_id"],
            "latest_threshold": s["latest_threshold"],
            "avg_precision": round(sum(s["precision_values"]) / len(s["precision_values"]), 4)
            if s["precision_values"] else None,
            "avg_recall": round(sum(s["recall_values"]) / len(s["recall_values"]), 4)
            if s["recall_values"] else None,
            "avg_f1_score": round(sum(s["f1_values"]) / len(s["f1_values"]), 4)
            if s["f1_values"] else None,
            "has_evaluation_metrics": len(s["f1_values"]) > 0,
        })

    return {
        "total_runs_analyzed": len(rows),
        "model_count": len(summary),
        "models": summary,
    }


@router.get(
    "/models",
    response_model=dict,
    summary="List trained model versions (from DB)",
)
async def list_models(db: DbSession):
    """Return all registered model versions stored in the database."""
    from app.schemas.common import PaginationMeta

    items = await model_service.list_model_versions(db)
    return {
        "items": [ModelVersionSummary.model_validate(i).model_dump() for i in items],
        "pagination": PaginationMeta(
            page=1, page_size=max(1, len(items)), total=len(items),
            total_pages=1 if items else 0
        ).model_dump(),
    }


@router.get(
    "/models/{model_id}",
    response_model=ModelVersionOut,
    summary="Get model version detail",
)
async def get_model(db: DbSession, model_id: int = FPath(..., gt=0)):
    """Return a single model version by ID."""
    model = await model_service.get_model_version(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model version not found.")
    return model
