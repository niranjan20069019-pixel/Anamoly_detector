"""Analysis service: orchestrates training, inference, and result persistence.

Creates analysis runs, enqueues background jobs for long-running ML work,
and provides run listing/detail queries.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

import numpy as np
import pandas as pd
import time
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import AsyncSessionLocal
from app.models.database import (
    AnalysisRun,
    AnomalyEvent,
    Dataset,
    ModelVersion,
)
from app.schemas.analysis import (
    AnalysisListItem,
    AnalysisRunDetail,
    AnalysisRunResponse,
)
from app.services.background_jobs import job_processor
from app.services.ml_service import MLService


class AnalysisService:
    def __init__(self) -> None:
        self.ml = MLService()

    # ------------------------------------------------------------------ start

    async def start_analysis(
        self,
        db: AsyncSession,
        dataset_id: int,
        model_version_id: Optional[int] = None,
        algorithm: str = "lstm_autoencoder",
    ) -> AnalysisRunResponse:
        """Create a pending analysis run and enqueue a background job."""
        dataset = await db.get(Dataset, dataset_id)
        if not dataset:
            raise LookupError(f"Dataset {dataset_id} not found.")

        run = AnalysisRun(
            dataset_id=dataset_id,
            model_version_id=model_version_id,
            status="pending",
            total_rows=dataset.row_count,
            anomaly_count=0,
        )
        db.add(run)
        await db.flush()
        await db.refresh(run)

        run_id = run.id

        async def _job() -> None:
            await self._run_pipeline(run_id, dataset_id, model_version_id, algorithm)

        job_processor.enqueue(_job())

        return AnalysisRunResponse.model_validate(run)

    # ------------------------------------------------------------------ list

    async def list_analysis_runs(
        self, db: AsyncSession, page: int = 1, page_size: int = 20
    ) -> tuple[list[AnalysisListItem], int]:
        """Paginated list of analysis runs with dataset/model names, newest first."""
        count_q = select(func.count(AnalysisRun.id))
        total = (await db.execute(count_q)).scalar_one()

        q = (
            select(AnalysisRun, Dataset.filename.label("dataset_filename"),
                   ModelVersion.model_name.label("model_name"))
            .join(Dataset, AnalysisRun.dataset_id == Dataset.id)
            .outerjoin(ModelVersion, AnalysisRun.model_version_id == ModelVersion.id)
            .order_by(AnalysisRun.started_at.desc().nullslast(),
                      AnalysisRun.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = (await db.execute(q)).all()

        items = [
            AnalysisListItem(
                id=r.AnalysisRun.id,
                dataset_id=r.AnalysisRun.dataset_id,
                dataset_filename=r.dataset_filename,
                model_version_id=r.AnalysisRun.model_version_id,
                model_name=r.model_name,
                status=r.AnalysisRun.status,
                anomaly_count=r.AnalysisRun.anomaly_count,
                started_at=r.AnalysisRun.started_at.isoformat()
                if r.AnalysisRun.started_at else None,
                completed_at=r.AnalysisRun.completed_at.isoformat()
                if r.AnalysisRun.completed_at else None,
            )
            for r in rows
        ]
        return items, total

    # ------------------------------------------------------------------ get

    async def get_analysis_run(
        self, db: AsyncSession, run_id: int
    ) -> Optional[AnalysisRunDetail]:
        """Return a single analysis run with linked dataset/model info."""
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
            id=r.id,
            dataset_id=r.dataset_id,
            dataset_filename=row.dataset_filename,
            model_version_id=r.model_version_id,
            model_name=row.model_name,
            status=r.status,
            started_at=r.started_at.isoformat() if r.started_at else None,
            completed_at=r.completed_at.isoformat() if r.completed_at else None,
            total_rows=r.total_rows,
            anomaly_count=r.anomaly_count,
            duration_seconds=r.duration_seconds,
            metrics=r.metrics,
        )

    # ----------------------------------------------------------------- pipeline

    async def _run_pipeline(
        self, run_id: int, dataset_id: int, model_version_id: Optional[int], algorithm: str
    ) -> None:
        """Background job: train/infer, persist anomalies, update run."""
        async with AsyncSessionLocal() as session:
            try:
                await self._execute_pipeline(
                    session, run_id, dataset_id, model_version_id, algorithm
                )
            except Exception as exc:  # noqa: BLE001
                run = await session.get(AnalysisRun, run_id)
                if run:
                    run.status = "failed"
                    run.completed_at = datetime.now(timezone.utc)
                    run.metrics = {"error": str(exc)}
                    await session.commit()
                raise

    async def _execute_pipeline(
        self,
        session: AsyncSession,
        run_id: int,
        dataset_id: int,
        model_version_id: Optional[int],
        algorithm: str,
    ) -> None:
        run = await session.get(AnalysisRun, run_id)
        dataset = await session.get(Dataset, dataset_id)
        if not run or not dataset:
            return

        run.status = "running"
        run.started_at = datetime.now(timezone.utc)
        await session.commit()

        start = time.time()

        # 1. Load dataset
        df, meta = self.ml.load_dataset(
            stored_path=dataset.stored_path,
            timestamp_column=dataset.timestamp_column,
            feature_columns=dataset.feature_columns,
        )

        feature_columns = dataset.feature_columns
        timestamp_column = dataset.timestamp_column
        # Auto-detect a binary ground-truth label column (is_anomaly / attack / label).
        label_col = None
        for _c in ("is_anomaly", "anomaly", "attack", "label", "target"):
            if _c in df.columns:
                try:
                    _vals = df[_c].dropna().unique()
                    if len(_vals) == 2 and set(_vals.tolist()).issubset({0, 1}):
                        label_col = _c
                        break
                except Exception:
                    continue
        labels = df[label_col].values if label_col is not None else None

        # 2. Determine model: reuse existing or train fresh
        model_path = scaler_path = metadata_path = None
        threshold = None
        feature_schema = list(feature_columns)
        window_size = 30

        if model_version_id:
            mv = await session.get(ModelVersion, model_version_id)
            if mv:
                algorithm = mv.algorithm
                model_path = mv.artifact_path
                scaler_path = mv.scaler_path
                metadata_path = mv.metadata_path
                feature_schema = mv.feature_schema or list(feature_columns)
                window_size = mv.window_size or 30
                threshold = mv.threshold

        # 3. Train or predict
        prediction: dict[str, Any]
        if algorithm == "lstm_autoencoder":
            if model_path and scaler_path and metadata_path:
                prediction = self.ml.predict_lstm(
                    df=df,
                    timestamp_column=timestamp_column,
                    model_path=model_path,
                    scaler_path=scaler_path,
                    metadata_path=metadata_path,
                )
            else:
                trained = self.ml.train_lstm(
                    df=df,
                    timestamp_column=timestamp_column,
                    feature_columns=feature_columns,
                    run_tag=f"run_{run_id}",
                )
                algorithm = trained["algorithm"]
                model_path = trained["model_path"]
                scaler_path = trained["scaler_path"]
                metadata_path = trained["metadata_path"]
                threshold = trained["threshold"]
                feature_schema = trained["feature_columns"]
                window_size = trained["window_size"]
                prediction = self.ml.predict_lstm(
                    df=df,
                    timestamp_column=timestamp_column,
                    model_path=model_path,
                    scaler_path=scaler_path,
                    metadata_path=metadata_path,
                )
        elif algorithm == "isolation_forest":
            if model_path:
                prediction = self.ml.predict_isolation_forest(
                    df=df,
                    feature_columns=feature_columns,
                    model_path=model_path,
                    timestamp_column=timestamp_column,
                )
                threshold = prediction["threshold"]
            else:
                trained = self.ml.train_isolation_forest(
                    df=df, feature_columns=feature_columns
                )
                algorithm = trained["algorithm"]
                model_path = trained["model_path"]
                threshold = trained["threshold"]
                prediction = self.ml.predict_isolation_forest(
                    df=df,
                    feature_columns=feature_columns,
                    model_path=model_path,
                    timestamp_column=timestamp_column,
                )
        elif algorithm == "robust_zscore":
            if model_path:
                prediction = self.ml.predict_robust_zscore(
                    df=df,
                    feature_columns=feature_columns,
                    timestamp_column=timestamp_column,
                    model_path=model_path,
                    threshold=threshold,
                )
                threshold = prediction["threshold"]
            else:
                trained = self.ml.train_robust_zscore(
                    df=df,
                    feature_columns=feature_columns,
                    timestamp_column=timestamp_column,
                    label_col="is_anomaly" if "is_anomaly" in df.columns else None,
                )
                algorithm = trained["algorithm"]
                model_path = trained["model_path"]
                threshold = trained["threshold"]
                prediction = self.ml.predict_robust_zscore(
                    df=df,
                    feature_columns=feature_columns,
                    timestamp_column=timestamp_column,
                    model_path=model_path,
                    threshold=threshold,
                )
        elif algorithm == "ensemble":
            model_artifacts = {}
            if model_version_id:
                mv = await session.get(ModelVersion, model_version_id)
                if mv and mv.algorithm == "ensemble":
                    # ensemble stores its config in metrics/feature_schema; artifacts
                    # for sub-models are referenced by the individual model versions.
                    pass
            prediction = self.ml.run_ensemble_detection(
                df=df,
                feature_columns=feature_columns,
                timestamp_column=timestamp_column,
                model_artifacts=model_artifacts,
                weights=None,
                train_missing=True,
            )
            threshold = prediction["threshold"]
            # Ensemble exposes weighted_scores; alias as scores for downstream
            # event persistence and metrics.
            prediction["scores"] = prediction.get("weighted_scores", [])
            prediction["events"] = [
                {
                    "timestamp": a["timestamp"],
                    "anomaly_score": a["ensemble_score"],
                    "threshold": prediction["threshold"],
                    "severity": a["severity"],
                    "category": a["category"],
                    "sensor": a["sensor"],
                    "explanation": a["explanation"],
                    "responsible_models": a["responsible_models"],
                    "is_sensor_fault": a["is_sensor_fault"],
                }
                for a in prediction.get("assessments", [])
            ]
            prediction["n_windows"] = len(prediction["flags"])
            prediction["inference_time_seconds"] = None
        else:
            # statistical baseline
            prediction = self.ml.predict_statistical(
                df=df,
                feature_columns=feature_columns,
                method=algorithm,
            )
            threshold = prediction.get("threshold", 0.0)

        # 4. Persist model version (if freshly trained)
        if not model_version_id:
            mv = ModelVersion(
                model_name=algorithm,
                algorithm=algorithm,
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

        # 5. Persist anomaly events
        flags = prediction.get("flags", [])
        scores = prediction.get("scores", [])
        timestamps = prediction.get("timestamps", [])
        events = prediction.get("events", [])

        # Window-aligned models (lstm/usad/ensemble) emit fewer flags than rows.
        # Map each flag index back to the corresponding row in df so feature
        # values and timestamps reference the correct observation.
        row_offset = max(0, len(df) - len(flags))

        anomaly_count = 0
        for i, flag in enumerate(flags):
            if not flag:
                continue
            anomaly_count += 1
            row_idx = i + row_offset
            ts = timestamps[i] if i < len(timestamps) else None
            score = float(scores[i]) if i < len(scores) else 0.0
            feature_values = None
            if 0 <= row_idx < len(df):
                feature_values = {
                    col: float(df[col].iloc[row_idx])
                    for col in feature_columns
                    if col in df.columns
                }
            ev = AnomalyEvent(
                analysis_run_id=run_id,
                timestamp=datetime.fromisoformat(ts) if ts else datetime.now(timezone.utc),
                anomaly_score=score,
                threshold=float(threshold or 0.0),
                severity=self.ml._severity(score, float(threshold or 0.0)),
                feature_values=feature_values,
            )
            session.add(ev)

        # 6. Evaluation metrics (if labels exist)
        metrics: dict[str, Any] = {
            "algorithm": algorithm,
            "threshold": float(threshold or 0.0),
            "n_windows": prediction.get("n_windows", len(flags)),
            "n_anomalies": anomaly_count,
            "inference_time_seconds": prediction.get("inference_time_seconds"),
        }
        if labels is not None:
            # Align labels to the scored (window-aligned) dimension so lengths
            # match for windowed models (lstm/usad/ensemble).
            labels_eval = labels[row_offset:] if row_offset > 0 else labels
            n_days = self._compute_n_days(df, timestamp_column)
            eval_result = self.ml.evaluate(
                flags=np.asarray(flags, dtype=bool),
                labels=labels_eval,
                n_days=n_days,
                inference_time_seconds=prediction.get("inference_time_seconds"),
            )
            metrics["evaluation"] = eval_result

        duration = time.time() - start

        # 7. Finalize run
        run.status = "completed"
        run.completed_at = datetime.now(timezone.utc)
        run.anomaly_count = anomaly_count
        run.duration_seconds = duration
        run.metrics = metrics
        await session.commit()

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def _compute_n_days(df, timestamp_column: str) -> Optional[float]:
        try:
            ts = pd.to_datetime(df[timestamp_column])
            span = ts.max() - ts.min()
            return max(span.total_seconds() / 86400.0, 1e-6)
        except Exception:
            return None


analysis_service = AnalysisService()
