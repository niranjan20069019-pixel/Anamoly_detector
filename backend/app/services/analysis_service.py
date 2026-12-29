"""Analysis service: orchestrates training, inference, and result persistence.

Supports all six models:
  robust_zscore | isolation_forest | lstm_autoencoder | usad | random_forest |
  lstm_forecasting | ensemble | auto

The 'auto' algorithm triggers the Intelligent Auto Model Selector which profiles
the dataset and picks the most compatible model automatically.

Analysis runs are processed asynchronously in background worker threads.
Stage-level progress is written back to the database so the frontend can poll
for meaningful status updates.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import AsyncSessionLocal
from app.models.database import AnalysisRun, AnomalyEvent, Dataset, ModelVersion
from app.schemas.analysis import (
    AnalysisListItem,
    AnalysisRunDetail,
    AnalysisRunResponse,
)
from app.services.background_jobs import job_processor
from app.services.ml_service import MLService
from app.services.explanation_service import explanation_engine

logger = logging.getLogger(__name__)

# Stages shown to the user in order
STAGES = [
    "validating",
    "profiling",
    "selecting_model",
    "preprocessing",
    "running_model",
    "generating_results",
    "complete",
]


class AnalysisService:
    def __init__(self) -> None:
        self.ml = MLService()

    # ------------------------------------------------------------------ start

    async def start_analysis(
        self,
        db: AsyncSession,
        dataset_id: int,
        model_version_id: Optional[int] = None,
        algorithm: str = "auto",
        selected_models: Optional[list[str]] = None,
    ) -> AnalysisRunResponse:
        """Create a pending analysis run and enqueue a background job.

        Prevents enqueuing a duplicate job for the same dataset if one is
        already running.
        """
        dataset = await db.get(Dataset, dataset_id)
        if not dataset:
            raise LookupError(f"Dataset {dataset_id} not found.")

        # Prevent duplicate background jobs for the same dataset
        existing_q = (
            select(AnalysisRun)
            .where(AnalysisRun.dataset_id == dataset_id)
            .where(AnalysisRun.status.in_(["pending", "running"]))
            .limit(1)
        )
        existing_run = (await db.execute(existing_q)).scalar_one_or_none()
        if existing_run:
            logger.info(
                "Dataset %d already has an active run (%d, %s) — returning that run.",
                dataset_id, existing_run.id, existing_run.status,
            )
            return AnalysisRunResponse.model_validate(existing_run)

        run = AnalysisRun(
            dataset_id=dataset_id,
            model_version_id=model_version_id,
            status="pending",
            stage="queued",
            total_rows=dataset.row_count,
            anomaly_count=0,
        )
        db.add(run)
        await db.flush()
        await db.refresh(run)
        run_id = run.id

        async def _job() -> None:
            await self._run_pipeline(
                run_id, dataset_id, model_version_id, algorithm, selected_models
            )

        job_processor.enqueue(_job())
        return AnalysisRunResponse.model_validate(run)

    # ------------------------------------------------------------------ list

    async def list_analysis_runs(self, db, page=1, page_size=20, dataset_id=None):
        count_q = select(func.count(AnalysisRun.id))
        if dataset_id is not None:
            count_q = count_q.where(AnalysisRun.dataset_id == dataset_id)
        total = (await db.execute(count_q)).scalar_one()
        q = (
            select(AnalysisRun, Dataset.filename.label("dataset_filename"),
                   ModelVersion.model_name.label("model_name"))
            .join(Dataset, AnalysisRun.dataset_id == Dataset.id)
            .outerjoin(ModelVersion, AnalysisRun.model_version_id == ModelVersion.id)
            .order_by(AnalysisRun.started_at.desc().nullslast(), AnalysisRun.id.desc())
            .offset((page - 1) * page_size).limit(page_size)
        )
        if dataset_id is not None:
            q = q.where(AnalysisRun.dataset_id == dataset_id)
        rows = (await db.execute(q)).all()
        items = [
            AnalysisListItem(
                id=r.AnalysisRun.id, dataset_id=r.AnalysisRun.dataset_id,
                dataset_filename=r.dataset_filename,
                model_version_id=r.AnalysisRun.model_version_id,
                model_name=r.model_name, status=r.AnalysisRun.status,
                stage=getattr(r.AnalysisRun, "stage", None),
                anomaly_count=r.AnalysisRun.anomaly_count,
                started_at=r.AnalysisRun.started_at.isoformat() if r.AnalysisRun.started_at else None,
                completed_at=r.AnalysisRun.completed_at.isoformat() if r.AnalysisRun.completed_at else None,
            )
            for r in rows
        ]
        return items, total

    # ------------------------------------------------------------------ get

    async def get_analysis_run(self, db, run_id: int):
        q = (
            select(AnalysisRun, Dataset.filename.label("dataset_filename"),
                   ModelVersion.model_name.label("model_name"))
            .join(Dataset, AnalysisRun.dataset_id == Dataset.id)
            .outerjoin(ModelVersion, AnalysisRun.model_version_id == ModelVersion.id)
            .where(AnalysisRun.id == run_id)
        )
        row = (await db.execute(q)).first()
        if not row:
            return None
        r = row.AnalysisRun
        return AnalysisRunDetail(
            id=r.id, dataset_id=r.dataset_id, dataset_filename=row.dataset_filename,
            model_version_id=r.model_version_id, model_name=row.model_name,
            status=r.status,
            stage=getattr(r, "stage", None),
            started_at=r.started_at.isoformat() if r.started_at else None,
            completed_at=r.completed_at.isoformat() if r.completed_at else None,
            total_rows=r.total_rows, anomaly_count=r.anomaly_count,
            duration_seconds=r.duration_seconds, metrics=r.metrics,
            profile_result=getattr(r, "profile_result", None),
            model_selection=getattr(r, "model_selection", None),
        )

    # ----------------------------------------------------------------- pipeline

    async def _run_pipeline(
        self, run_id: int, dataset_id: int,
        model_version_id: Optional[int], algorithm: str,
        selected_models: Optional[list[str]] = None,
    ) -> None:
        async with AsyncSessionLocal() as session:
            try:
                await self._execute_pipeline(
                    session, run_id, dataset_id, model_version_id, algorithm, selected_models
                )
            except Exception as exc:
                logger.exception("Analysis run %d failed", run_id)
                run = await session.get(AnalysisRun, run_id)
                if run:
                    run.status = "failed"
                    run.stage = "failed"
                    run.completed_at = datetime.now(timezone.utc)
                    run.metrics = {"error": str(exc)}
                    await session.commit()
                raise

    async def _set_stage(self, session, run: AnalysisRun, stage: str) -> None:
        """Update run stage and flush so pollers see progress immediately."""
        run.stage = stage
        await session.commit()

    async def _execute_pipeline(
        self, session, run_id, dataset_id, model_version_id, algorithm,
        selected_models=None,
    ):
        t_total = time.perf_counter()
        timing: dict[str, float] = {}

        run = await session.get(AnalysisRun, run_id)
        dataset = await session.get(Dataset, dataset_id)
        if not run or not dataset:
            return

        run.status = "running"
        run.stage = "validating"
        run.started_at = datetime.now(timezone.utc)
        await session.commit()

        # ---------------------------------------------------------------- 1. Load dataset
        t0 = time.perf_counter()
        df, meta = self.ml.load_dataset(
            stored_path=dataset.stored_path,
            timestamp_column=dataset.timestamp_column,
            feature_columns=dataset.feature_columns,
        )
        feature_columns = dataset.feature_columns
        timestamp_column = dataset.timestamp_column
        timing["load_seconds"] = round(time.perf_counter() - t0, 4)
        logger.info("[run=%d] Dataset loaded: %d rows, %d features in %.3fs",
                    run_id, len(df), len(feature_columns), timing["load_seconds"])

        # Auto-detect label column (name alias with values within {0,1};
        # single-class all-zero labels count as ground truth too)
        label_col = None
        for _c in ("is_anomaly", "anomaly", "attack", "label", "target"):
            if _c in df.columns or any(c.lower() == _c for c in df.columns):
                _match = next((c for c in df.columns if c == _c or c.lower() == _c), None)
                if _match is None:
                    continue
                try:
                    _vals = df[_match].dropna().unique()
                    if len(_vals) <= 2 and set(map(float, _vals)).issubset({0.0, 1.0}):
                        label_col = _match
                        break
                except Exception:
                    continue
        labels = df[label_col].values if label_col else None
        # Labeled evaluation (and supervised training) only makes sense when
        # both classes are present; single-class labels are still reported as
        # the dataset's ground-truth column without producing NaN metrics.
        labels_both_classes = None
        if label_col is not None:
            try:
                _uniq = set(map(float, pd.Series(labels).dropna().unique()))
                if _uniq == {0.0, 1.0}:
                    labels_both_classes = labels
            except Exception:
                labels_both_classes = None

        # ---------------------------------------------------------------- 2. Dataset profiling
        await self._set_stage(session, run, "profiling")
        t0 = time.perf_counter()

        profile = None
        profile_dict: dict[str, Any] = {}
        try:
            from ml.src.dataset_profiler import profile_dataset
            # Pass the original file size if available
            import os
            file_bytes = os.path.getsize(dataset.stored_path) if os.path.exists(dataset.stored_path) else 0
            profile = profile_dataset(
                df=df,
                feature_columns=feature_columns,
                timestamp_column=timestamp_column,
                dataset_size_bytes=file_bytes,
            )
            # Serialise to JSON-safe dict
            profile_dict = {
                "n_rows": profile.n_rows,
                "n_columns": profile.n_columns,
                "n_numeric_features": profile.n_numeric_features,
                "n_categorical_features": profile.n_categorical_features,
                "is_univariate": profile.is_univariate,
                "has_timestamp": profile.has_timestamp,
                "sampling_freq_seconds": profile.sampling_freq_seconds,
                "sampling_irregular": profile.sampling_irregular,
                "missing_value_pct": round(profile.missing_value_pct, 2),
                "duplicate_row_pct": round(profile.duplicate_row_pct, 2),
                "has_extreme_outliers": profile.has_extreme_outliers,
                "has_trend": profile.has_trend,
                "has_seasonality": profile.has_seasonality,
                "is_stationary": profile.is_stationary,
                "autocorrelation_strength": round(profile.autocorrelation_strength, 4),
                "noise_level": round(profile.noise_level, 4),
                "estimated_cost": profile.estimated_cost,
                "dataset_size_mb": round(profile.dataset_size_mb, 3),
                "large_dataset": profile.large_dataset,
                "profiling_seconds": round(profile.profiling_seconds, 4),
            }
            run.profile_result = profile_dict
            await session.commit()
            timing["profiling_seconds"] = round(time.perf_counter() - t0, 4)
            logger.info("[run=%d] Profiling complete in %.3fs: cost=%s univariate=%s",
                        run_id, timing["profiling_seconds"],
                        profile.estimated_cost, profile.is_univariate)
        except Exception as exc:
            timing["profiling_seconds"] = round(time.perf_counter() - t0, 4)
            logger.warning("[run=%d] Dataset profiling failed (non-fatal): %s", run_id, exc)

        # ---------------------------------------------------------------- 3. Intelligent model selection
        await self._set_stage(session, run, "selecting_model")
        t0 = time.perf_counter()

        selection_dict: dict[str, Any] = {}
        effective_algorithm = algorithm

        if algorithm == "auto" and profile is not None:
            try:
                from ml.src.model_selector import select_model
                selection = select_model(profile)
                effective_algorithm = selection.primary_model
                selection_dict = {
                    "primary_model": selection.primary_model,
                    "secondary_model": selection.secondary_model,
                    "selection_reason": selection.selection_reason,
                    "compatibility_score": selection.compatibility_score,
                    "estimated_cost": selection.estimated_cost,
                    "ensemble_recommended": selection.ensemble_recommended,
                    "alternative_models": selection.alternative_models,
                    "dataset_summary": selection.dataset_summary,
                    "all_scores": [
                        {
                            "model": s.model,
                            "score": round(s.score, 1),
                            "compatible": s.compatible,
                            "reasons": s.reasons[:3],
                            "disqualifiers": s.disqualifiers[:2],
                        }
                        for s in selection.all_scores
                    ],
                }
                # If ensemble is strongly recommended and cost is low/medium, use it
                if selection.ensemble_recommended and profile.estimated_cost != "high":
                    effective_algorithm = "ensemble"
                    selection_dict["selected_algorithm"] = "ensemble"
                    selection_dict["note"] = (
                        "Ensemble selected: top two models had similar scores "
                        "and computational cost allows it."
                    )
                else:
                    selection_dict["selected_algorithm"] = effective_algorithm

                run.model_selection = selection_dict
                await session.commit()
                logger.info("[run=%d] Auto-selected algorithm: '%s' (score=%.0f/100)",
                            run_id, effective_algorithm, selection.compatibility_score)
            except Exception as exc:
                logger.warning("[run=%d] Model selection failed, falling back to 'isolation_forest': %s",
                               run_id, exc)
                effective_algorithm = "isolation_forest"
                selection_dict = {
                    "primary_model": "isolation_forest",
                    "selection_reason": f"Auto-selection error — using fallback: {exc}",
                    "selected_algorithm": "isolation_forest",
                }
                run.model_selection = selection_dict
                await session.commit()
        elif algorithm == "auto" and profile is None:
            # Profile failed; fall back gracefully
            effective_algorithm = "isolation_forest"
            selection_dict = {
                "primary_model": "isolation_forest",
                "selection_reason": "Dataset profiling failed — using fallback.",
                "selected_algorithm": "isolation_forest",
            }
            run.model_selection = selection_dict
            await session.commit()
        else:
            # Explicit algorithm chosen by user; record it
            selection_dict = {
                "primary_model": effective_algorithm,
                "selection_reason": f"User specified '{effective_algorithm}' explicitly.",
                "selected_algorithm": effective_algorithm,
            }
            run.model_selection = selection_dict
            await session.commit()

        timing["selection_seconds"] = round(time.perf_counter() - t0, 4)

        # ---------------------------------------------------------------- 4. Run model
        await self._set_stage(session, run, "running_model")
        t0 = time.perf_counter()

        prediction: dict[str, Any]
        model_path = scaler_path = metadata_path = None
        threshold = None
        feature_schema = list(feature_columns)
        window_size = 30

        if model_version_id:
            mv = await session.get(ModelVersion, model_version_id)
            if mv:
                effective_algorithm = mv.algorithm
                model_path = mv.artifact_path
                scaler_path = mv.scaler_path
                metadata_path = mv.metadata_path
                feature_schema = mv.feature_schema or list(feature_columns)
                window_size = mv.window_size or 30
                threshold = mv.threshold

        try:
            if effective_algorithm == "ensemble":
                prediction = self.ml.run_ensemble_detection(
                    df=df, feature_columns=feature_columns,
                    timestamp_column=timestamp_column,
                    label_col=label_col,
                )
                prediction["scores"] = prediction.get("weighted_scores", [])
                prediction["events"] = [
                    {
                        "timestamp": a["timestamp"],
                        "anomaly_score": a["ensemble_score"],
                        "threshold": prediction["threshold"],
                        "severity": a["severity"],
                        "category": a["category"],
                        "sensor": a.get("sensor"),
                        "explanation": a.get("explanation"),
                        "is_sensor_fault": a.get("is_sensor_fault", False),
                        "responsible_models": a.get("responsible_models", []),
                    }
                    for a in prediction.get("assessments", [])
                ]
                prediction["n_windows"] = len(prediction["flags"])

            elif effective_algorithm == "lstm_autoencoder":
                if model_path and scaler_path and metadata_path:
                    prediction = self.ml.predict_lstm(
                        df=df, timestamp_column=timestamp_column,
                        model_path=model_path, scaler_path=scaler_path,
                        metadata_path=metadata_path,
                    )
                else:
                    trained = self.ml.train_lstm(
                        df=df, timestamp_column=timestamp_column,
                        feature_columns=feature_columns,
                        run_tag=f"run_{run_id}",
                    )
                    model_path, scaler_path, metadata_path = (
                        trained["model_path"], trained["scaler_path"], trained["metadata_path"]
                    )
                    threshold = trained["threshold"]
                    prediction = self.ml.predict_lstm(
                        df=df, timestamp_column=timestamp_column,
                        model_path=model_path, scaler_path=scaler_path,
                        metadata_path=metadata_path,
                    )

            elif effective_algorithm == "isolation_forest":
                if model_path:
                    prediction = self.ml.predict_isolation_forest(
                        df=df, feature_columns=feature_columns,
                        model_path=model_path, timestamp_column=timestamp_column,
                    )
                    threshold = prediction["threshold"]
                else:
                    trained = self.ml.train_isolation_forest(df=df, feature_columns=feature_columns)
                    model_path, threshold = trained["model_path"], trained["threshold"]
                    prediction = self.ml.predict_isolation_forest(
                        df=df, feature_columns=feature_columns,
                        model_path=model_path, timestamp_column=timestamp_column,
                    )

            elif effective_algorithm == "robust_zscore":
                if model_path:
                    prediction = self.ml.predict_robust_zscore(
                        df=df, feature_columns=feature_columns,
                        timestamp_column=timestamp_column,
                        model_path=model_path, threshold=threshold,
                    )
                    threshold = prediction["threshold"]
                else:
                    trained = self.ml.train_robust_zscore(
                        df=df, feature_columns=feature_columns,
                        timestamp_column=timestamp_column, label_col=label_col,
                    )
                    model_path, threshold = trained["model_path"], trained["threshold"]
                    prediction = self.ml.predict_robust_zscore(
                        df=df, feature_columns=feature_columns,
                        timestamp_column=timestamp_column,
                        model_path=model_path, threshold=threshold,
                    )

            elif effective_algorithm == "usad":
                if model_path and metadata_path:
                    prediction = self.ml.predict_usad(
                        df=df, feature_columns=feature_columns,
                        timestamp_column=timestamp_column,
                        model_path=model_path, metadata_path=metadata_path,
                    )
                    threshold = prediction["threshold"]
                else:
                    trained = self.ml.train_usad(
                        df=df, feature_columns=feature_columns,
                        timestamp_column=timestamp_column,
                    )
                    model_path, metadata_path, threshold = (
                        trained["model_path"], trained["metadata_path"], trained["threshold"]
                    )
                    prediction = self.ml.predict_usad(
                        df=df, feature_columns=feature_columns,
                        timestamp_column=timestamp_column,
                        model_path=model_path, metadata_path=metadata_path,
                        window_size=trained["window_size"],
                    )

            elif effective_algorithm == "random_forest":
                trained = self.ml.train_random_forest(
                    df=df, feature_columns=feature_columns,
                    timestamp_column=timestamp_column, label_col=label_col,
                )
                model_path, metadata_path, threshold = (
                    trained["model_path"], trained["metadata_path"], trained["threshold"]
                )
                prediction = self.ml.predict_random_forest(
                    df=df, feature_columns=feature_columns,
                    timestamp_column=timestamp_column,
                    model_path=model_path, metadata_path=metadata_path,
                )
                if not trained.get("available", False):
                    prediction["flags"] = [False] * len(df)
                    prediction["scores"] = [0.0] * len(df)

            elif effective_algorithm == "lstm_forecasting":
                trained = self.ml.train_lstm_forecasting(
                    df=df, feature_columns=feature_columns,
                    timestamp_column=timestamp_column,
                )
                forecast_result = self.ml.predict_lstm_forecasting(
                    df=df, feature_columns=feature_columns,
                    timestamp_column=timestamp_column,
                    model_path=trained["model_path"],
                    scaler_path=trained["scaler_path"],
                    metadata_path=trained["metadata_path"],
                    include_residual_signal=True,
                )
                duration = time.perf_counter() - t_total
                run.status = "completed"
                run.stage = "complete"
                run.completed_at = datetime.now(timezone.utc)
                run.anomaly_count = 0
                run.duration_seconds = duration
                timing["model_seconds"] = round(time.perf_counter() - t0, 4)
                run.metrics = {
                    "algorithm": "lstm_forecasting",
                    "forecast_metrics": forecast_result["metrics"],
                    "n_forecasts": forecast_result["n_sequences"],
                    "feature_columns": feature_columns,
                    "forecast_horizon": forecast_result["forecast_horizon"],
                    "forecast_data": forecast_result["forecasts"][:200],
                    "residual_signal": forecast_result["residual_anomaly_signal"],
                    "timing": timing,
                }
                await session.commit()
                return

            else:
                # Statistical fallback
                prediction = self.ml.predict_statistical(
                    df=df, feature_columns=feature_columns, method=effective_algorithm
                )
                threshold = prediction.get("threshold", 0.0)

        except Exception as exc:
            # Primary model failed — try fallback robust_zscore
            logger.error("[run=%d] Algorithm '%s' failed: %s — trying fallback robust_zscore",
                         run_id, effective_algorithm, exc)
            try:
                trained_fb = self.ml.train_robust_zscore(
                    df=df, feature_columns=feature_columns,
                    timestamp_column=timestamp_column,
                )
                prediction = self.ml.predict_robust_zscore(
                    df=df, feature_columns=feature_columns,
                    timestamp_column=timestamp_column,
                    model_path=trained_fb["model_path"],
                    threshold=trained_fb["threshold"],
                )
                model_path = trained_fb["model_path"]
                threshold = trained_fb["threshold"]
                effective_algorithm = "robust_zscore"
                # Record the fallback in model_selection
                if run.model_selection:
                    run.model_selection["fallback_used"] = True
                    run.model_selection["fallback_reason"] = str(exc)
                    run.model_selection["selected_algorithm"] = "robust_zscore"
                    await session.commit()
            except Exception as fb_exc:
                raise RuntimeError(
                    f"Primary algorithm '{effective_algorithm}' failed: {exc}. "
                    f"Fallback also failed: {fb_exc}"
                ) from exc

        timing["model_seconds"] = round(time.perf_counter() - t0, 4)
        logger.info("[run=%d] Model '%s' inference complete in %.3fs",
                    run_id, effective_algorithm, timing["model_seconds"])

        # ---------------------------------------------------------------- 5. Persist model version
        await self._set_stage(session, run, "generating_results")
        t0 = time.perf_counter()

        if not model_version_id:
            mv = ModelVersion(
                model_name=effective_algorithm,
                algorithm=effective_algorithm,
                artifact_path=model_path or "",
                scaler_path=scaler_path,
                metadata_path=metadata_path,
                feature_schema=feature_schema,
                window_size=window_size,
                threshold=threshold,
            )
            session.add(mv)
            await session.flush()
            run.model_version_id = mv.id

        # ---------------------------------------------------------------- 6. Persist anomaly events
        flags = prediction.get("flags", [])
        scores = prediction.get("scores", prediction.get("weighted_scores", []))
        timestamps = prediction.get("timestamps", [])
        assessments_list = prediction.get("assessments", [])

        # Score band for CRITICAL classification on single-model runs: the top
        # decile of flagged scores that also exceed twice the threshold.
        flagged_scores = [float(scores[i]) for i, f in enumerate(flags) if f]
        critical_score_band = float(np.percentile(flagged_scores, 90)) if flagged_scores else None

        # Build lookup from timestamp → assessment for ensemble runs
        assessment_lookup: dict[str, dict] = {}
        for a in assessments_list:
            assessment_lookup[str(a["timestamp"])] = a

        row_offset = max(0, len(df) - len(flags))
        anomaly_count = 0

        for i, flag in enumerate(flags):
            if not flag:
                continue
            anomaly_count += 1
            row_idx = i + row_offset
            ts = timestamps[i] if i < len(timestamps) else None
            score = float(scores[i]) if i < len(scores) else 0.0
            thresh = float(threshold or 0.0)

            a_data = assessment_lookup.get(str(ts), {})
            category = a_data.get("category")
            severity = a_data.get("severity") or self.ml._severity(score, thresh)
            sensor = a_data.get("sensor")
            explanation = a_data.get("explanation")
            is_sensor_fault = bool(a_data.get("is_sensor_fault", False))
            responsible_models = a_data.get("responsible_models", [effective_algorithm])

            feature_values = None
            if 0 <= row_idx < len(df):
                feature_values = {
                    col: float(df[col].iloc[row_idx])
                    for col in feature_columns if col in df.columns
                }

            # Backfill a data-driven explanation for events that the model /
            # assessment engine did not explain (e.g. single-model runs). This
            # only fills in the explanation text — it does not alter the
            # detection score, flag, threshold, or severity.
            if not explanation:
                try:
                    _expl = explanation_engine.explain_event(
                        event={
                            "timestamp": str(ts) if ts else None,
                            "anomaly_score": score,
                            "threshold": thresh,
                            "severity": severity or category or "WARNING",
                            "category": category,
                            "sensor": sensor,
                            "is_sensor_fault": is_sensor_fault,
                            "feature_values": feature_values or {},
                        },
                        df=df,
                        feature_columns=list(feature_columns),
                        timestamp_column=timestamp_column,
                        row_idx=row_idx,
                    )
                    explanation = _expl.narrative or explanation
                    sensor = sensor or _expl.affected_sensor
                except Exception:
                    pass

            # For single-model runs (no ensemble assessment) derive the
            # severity from the score-to-threshold ratio so the dashboard's
            # severity distribution is meaningful rather than uniformly WARNING.
            if category:
                display_severity = category
            elif thresh and thresh > 0:
                ratio = score / thresh
                top_band = critical_score_band is not None and score >= critical_score_band
                display_severity = "CRITICAL" if (ratio > 2.0 and top_band) else "WARNING"
            else:
                display_severity = severity or "WARNING"
            category = category or display_severity

            ev = AnomalyEvent(
                analysis_run_id=run_id,
                timestamp=datetime.fromisoformat(str(ts)) if ts else datetime.now(timezone.utc),
                anomaly_score=score,
                threshold=thresh,
                severity=display_severity,
                category=category or display_severity,
                model_name=", ".join(responsible_models) if responsible_models else effective_algorithm,
                sensor=sensor,
                explanation=explanation,
                is_sensor_fault=is_sensor_fault,
                feature_values=feature_values,
            )
            session.add(ev)

        # ---------------------------------------------------------------- 7. Persist score series
        # Downsampled (extremes- and flag-preserving) score curve persisted with
        # the run so the chart explorer can plot scores and the threshold
        # without re-running inference.
        from ml.src.chart_intelligence import build_score_series

        score_series = build_score_series(
            timestamps=timestamps or [],
            scores=scores or [],
            flags=flags or [],
            row_offset=row_offset,
        )

        # ---------------------------------------------------------------- 8. Metrics
        metrics: dict[str, Any] = {
            "algorithm": effective_algorithm,
            "threshold": float(threshold or 0.0),
            "n_windows": prediction.get("n_windows", len(flags)),
            "n_anomalies": anomaly_count,
            "inference_time_seconds": prediction.get("inference_time_seconds"),
            "timing": timing,
            "score_series": score_series,
            "score_series_points": len(score_series),
            "scored_rows": len(flags),
            "row_offset": int(row_offset),
            "label_column": label_col,
        }
        if profile_dict:
            metrics["dataset_profile"] = profile_dict
        if selection_dict:
            metrics["model_selection"] = selection_dict
        if "model_results" in prediction:
            metrics["model_results"] = prediction["model_results"]

        if labels_both_classes is not None:
            labels_eval = labels_both_classes[row_offset:] if row_offset > 0 else labels_both_classes
            n_days = self._compute_n_days(df, timestamp_column)
            eval_result = self.ml.evaluate(
                flags=np.asarray(flags, dtype=bool),
                labels=labels_eval,
                n_days=n_days,
                inference_time_seconds=prediction.get("inference_time_seconds"),
            )
            metrics["evaluation"] = eval_result

        timing["result_generation_seconds"] = round(time.perf_counter() - t0, 4)
        timing["total_seconds"] = round(time.perf_counter() - t_total, 4)
        metrics["timing"] = timing

        logger.info(
            "[run=%d] Pipeline complete: %d anomalies in %.3fs total "
            "(load=%.3f, profile=%.3f, select=%.3f, model=%.3f, results=%.3f)",
            run_id, anomaly_count, timing["total_seconds"],
            timing.get("load_seconds", 0), timing.get("profiling_seconds", 0),
            timing.get("selection_seconds", 0), timing.get("model_seconds", 0),
            timing["result_generation_seconds"],
        )

        run.status = "completed"
        run.stage = "complete"
        run.completed_at = datetime.now(timezone.utc)
        run.anomaly_count = anomaly_count
        run.duration_seconds = timing["total_seconds"]
        run.metrics = metrics
        await session.commit()

    @staticmethod
    def _compute_n_days(df, timestamp_column) -> Optional[float]:
        try:
            ts = pd.to_datetime(df[timestamp_column])
            span = ts.max() - ts.min()
            return max(span.total_seconds() / 86400.0, 1e-6)
        except Exception:
            return None


analysis_service = AnalysisService()
