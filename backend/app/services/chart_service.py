"""Chart service: intelligent visualization payloads.

Builds the dataset-level chart payload (downsampled, extremes-preserving
series, robust sensor statistics, scale analysis, data-quality notes, dataset
runs, and the recommended chart type) and the run-level overlay payload
(anomaly events aligned to dataset rows, and the persisted anomaly score
series with the model decision threshold).

All numbers come from the uploaded file and persisted run results; nothing is
fabricated. When a run did not persist a score series, the payload says so
instead of inventing scores.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import pandas as pd
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import AnalysisRun, AnomalyEvent, Dataset, ModelVersion
from ml.src import chart_intelligence as ci
from ml.src.data_loader import load_csv

logger = logging.getLogger(__name__)

# Upper bound of anomaly events returned per run for overlay rendering.
_MAX_OVERLAY_EVENTS = 5000


def _naive_ts(value: Any) -> Optional[pd.Timestamp]:
    """Parse any stored timestamp into a tz-naive pandas Timestamp."""
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return None
    if ts is pd.NaT:
        return None
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts


def _timestamp_index_map(df: pd.DataFrame, timestamp_column: Optional[str]) -> dict[pd.Timestamp, int]:
    """Map each dataset timestamp to its row index (timestamps are unique after load)."""
    if not timestamp_column or timestamp_column not in df.columns:
        return {}
    mapping: dict[pd.Timestamp, int] = {}
    for idx, value in enumerate(df[timestamp_column].tolist()):
        ts = _naive_ts(value)
        if ts is not None:
            mapping.setdefault(ts, idx)
    return mapping


def _sampling_info(df: pd.DataFrame, timestamp_column: Optional[str]) -> tuple[Optional[float], bool]:
    if not timestamp_column or timestamp_column not in df.columns:
        return None, False
    try:
        ts = pd.to_datetime(df[timestamp_column], errors="coerce").dropna()
        if len(ts) < 3:
            return None, False
        diffs = ts.sort_values().diff().dropna().dt.total_seconds()
        if diffs.empty:
            return None, False
        median_gap = float(diffs.median())
        if median_gap <= 0:
            return None, False
        irregular = float(diffs.std()) / median_gap > 0.20
        return median_gap, irregular
    except Exception:  # pragma: no cover - defensive
        return None, False


class ChartService:
    """Builds visualization payloads for datasets and analysis runs."""

    # ------------------------------------------------------------- dataset

    async def get_dataset_visualization(
        self,
        db: AsyncSession,
        dataset_id: int,
        max_points: int = ci.DEFAULT_MAX_POINTS,
    ) -> dict:
        dataset = await db.get(Dataset, dataset_id)
        if not dataset:
            raise LookupError(f"Dataset {dataset_id} not found.")

        result = load_csv(
            path=dataset.stored_path,
            timestamp_column=dataset.timestamp_column,
            feature_columns=dataset.feature_columns,
        )
        if not result.is_valid:
            raise ValueError("; ".join(result.error_messages) or "Dataset file could not be parsed.")

        df = result.dataframe
        timestamp_column = result.timestamp_column or dataset.timestamp_column
        feature_columns = result.feature_columns or list(dataset.feature_columns)
        n_rows = len(df)

        # --- Sensor statistics, scale analysis, sensor ranking ---
        summaries = ci.summarize_sensors(df, feature_columns)
        scale = ci.detect_scale_mismatch(summaries)
        primary_sensors = ci.select_primary_sensors(summaries, max_sensors=3)
        anomalous = ci.anomalous_sensors(summaries)

        # --- Ground-truth label info (never mixed with model predictions) ---
        label_column = result.label_column
        label_present = label_column is not None and label_column in df.columns
        attack_count = 0
        normal_count = 0
        attack_indices: set[int] = set()
        if label_present:
            try:
                lab = pd.to_numeric(df[label_column], errors="coerce").fillna(0)
                attack_count = int((lab != 0).sum())
                normal_count = int((lab == 0).sum())
                attack_indices = {
                    int(i) for i in df.index[lab.to_numpy() != 0]
                }
            except Exception:  # pragma: no cover - defensive
                label_present = False

        # --- Runs for this dataset (model-run selector) ---
        run_q = (
            select(AnalysisRun, ModelVersion.model_name.label("model_name"))
            .outerjoin(ModelVersion, AnalysisRun.model_version_id == ModelVersion.id)
            .where(AnalysisRun.dataset_id == dataset_id)
            .order_by(AnalysisRun.completed_at.desc().nullslast(), AnalysisRun.id.desc())
        )
        run_rows = (await db.execute(run_q)).all()

        runs: list[dict] = []
        latest_run_id: Optional[int] = None
        latest_has_scores = False
        any_has_scores = False
        latest_algorithm: Optional[str] = None
        for row in run_rows:
            run = row.AnalysisRun
            metrics = run.metrics or {}
            has_scores = bool(run.status == "completed" and metrics.get("score_series"))
            runs.append(
                {
                    "id": run.id,
                    "dataset_id": run.dataset_id,
                    "status": run.status,
                    "stage": run.stage,
                    "algorithm": metrics.get("algorithm") or row.model_name,
                    "model_name": row.model_name,
                    "anomaly_count": run.anomaly_count,
                    "threshold": metrics.get("threshold"),
                    "has_scores": has_scores,
                    "completed_at": run.completed_at.isoformat() if run.completed_at else None,
                }
            )
            if run.status == "completed":
                if latest_run_id is None:
                    latest_run_id = run.id
                    latest_has_scores = has_scores
                    latest_algorithm = metrics.get("algorithm") or row.model_name
                # Recommendation should surface the score view when any
                # completed run persisted a score series.
                any_has_scores = any_has_scores or has_scores

        # Sensor-fault presence for the latest completed run feeds the
        # recommendation text (timeline highlights purple fault candidates).
        has_sensor_faults = False
        if latest_run_id is not None:
            fault_q = (
                select(func.count(AnomalyEvent.id))
                .where(AnomalyEvent.analysis_run_id == latest_run_id)
                .where(AnomalyEvent.is_sensor_fault == 1)
            )
            fault_count = (await db.execute(fault_q)).scalar_one()
            has_sensor_faults = bool(fault_count)

        # --- Downsampling: preserve spikes, extremes, and label rows ---
        preserve: set[int] = ci.extreme_row_indices(summaries, df)
        preserve |= attack_indices
        indices = ci.downsample_indices(n_rows, max_points, preserve=preserve)
        rows = ci.build_series_rows(
            df, feature_columns, timestamp_column, indices, label_column=label_column
        )

        # --- Data quality ---
        sampling_freq, sampling_irregular = _sampling_info(df, timestamp_column)
        notes: list[str] = []
        if not timestamp_column or timestamp_column not in df.columns:
            notes.append("No timestamp column detected; the record index is used on the X-axis.")
        if result.invalid_timestamps:
            notes.append(
                f"{result.dropped_invalid_timestamp_rows} row(s) dropped for invalid timestamps."
            )
        if result.deduplicated_timestamp_rows:
            notes.append(
                f"{result.deduplicated_timestamp_rows} duplicate timestamp row(s) resolved (keep-last)."
            )
        if result.constant_columns:
            notes.append(
                f"Constant sensor column(s) excluded from modelling: {', '.join(result.constant_columns[:8])}"
            )
        if sampling_irregular:
            notes.append("Timestamps are irregularly sampled; gaps are shown as-is, not interpolated in charts.")
        missing_sensors = [s.name for s in summaries if s.missing > 0]
        if missing_sensors:
            notes.append(f"Missing values present in: {', '.join(missing_sensors[:8])}")
        if len(indices) < n_rows:
            notes.append(
                f"Series downsampled from {n_rows} to {len(indices)} points for rendering; "
                "spikes, extremes, and labelled rows are preserved."
            )

        recommendation = ci.recommend_chart(
            n_sensors=len(feature_columns),
            n_rows=n_rows,
            has_timestamp=bool(timestamp_column and timestamp_column in df.columns),
            mixed_scales=scale["mixed_scales"],
            label_present=label_present,
            attack_count=attack_count,
            has_run=latest_run_id is not None,
            has_scores=any_has_scores or latest_has_scores,
            primary_sensors=primary_sensors,
            has_sensor_faults=has_sensor_faults,
        ).as_dict()
        if latest_algorithm:
            recommendation["reasons"].append(
                f"Latest completed run used algorithm '{latest_algorithm}'."
            )

        return {
            "dataset_id": dataset_id,
            "filename": dataset.filename,
            "row_count": n_rows,
            "timestamp_column": timestamp_column,
            "feature_columns": feature_columns,
            "sensors": [s.as_dict() for s in summaries],
            "primary_sensors": primary_sensors,
            "anomalous_sensors": anomalous,
            "scale": scale,
            "label": {
                "present": label_present,
                "column": label_column if label_present else None,
                "normal_count": normal_count if label_present else None,
                "attack_count": attack_count if label_present else None,
            },
            "quality": {
                "invalid_timestamp_rows": result.dropped_invalid_timestamp_rows,
                "duplicate_timestamp_rows": result.deduplicated_timestamp_rows,
                "constant_columns": list(result.constant_columns or []),
                "sampling_freq_seconds": sampling_freq,
                "sampling_irregular": sampling_irregular,
                "notes": notes,
            },
            "series": {
                "timestamp_column": timestamp_column,
                "points": len(rows),
                "total_rows": n_rows,
                "downsampled": len(indices) < n_rows,
                "rows": rows,
            },
            "runs": runs,
            "latest_run_id": latest_run_id,
            "recommendation": recommendation,
        }

    # ---------------------------------------------------------------- run

    async def get_run_visualization(
        self,
        db: AsyncSession,
        run_id: int,
    ) -> dict:
        run = await db.get(AnalysisRun, run_id)
        if not run:
            raise LookupError(f"Analysis run {run_id} not found.")
        dataset = await db.get(Dataset, run.dataset_id)
        if not dataset:
            raise LookupError(f"Dataset {run.dataset_id} not found.")

        model_name: Optional[str] = None
        if run.model_version_id:
            mv = await db.get(ModelVersion, run.model_version_id)
            if mv:
                model_name = mv.model_name

        metrics: dict[str, Any] = run.metrics or {}
        threshold = metrics.get("threshold")
        algorithm = metrics.get("algorithm") or model_name

        # --- Align anomaly events to dataset rows ---
        df: Optional[pd.DataFrame] = None
        ts_map: dict[pd.Timestamp, int] = {}
        total_rows = run.total_rows or dataset.row_count
        try:
            load_result = load_csv(
                path=dataset.stored_path,
                timestamp_column=dataset.timestamp_column,
                feature_columns=dataset.feature_columns,
            )
            if load_result.is_valid:
                df = load_result.dataframe
                ts_map = _timestamp_index_map(df, load_result.timestamp_column)
                total_rows = len(df)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Run %d: dataset reload for alignment failed: %s", run_id, exc)

        event_q = (
            select(AnomalyEvent)
            .where(AnomalyEvent.analysis_run_id == run_id)
            .order_by(AnomalyEvent.timestamp.asc())
            .limit(_MAX_OVERLAY_EVENTS)
        )
        events = (await db.execute(event_q)).scalars().all()

        anomalies: list[dict] = []
        severity_counts: dict[str, int] = {}
        sensor_fault_rows: list[int] = []
        truncated_events = len(events) >= _MAX_OVERLAY_EVENTS
        for ev in events:
            ts_key = _naive_ts(ev.timestamp)
            row_index = ts_map.get(ts_key) if ts_key is not None else None
            anomalies.append(
                {
                    "row_index": row_index,
                    "timestamp": ev.timestamp.isoformat() if ev.timestamp else str(ev.timestamp),
                    "anomaly_score": float(ev.anomaly_score),
                    "threshold": float(ev.threshold),
                    "severity": ev.severity,
                    "category": ev.category,
                    "model_name": ev.model_name,
                    "sensor": ev.sensor,
                    "explanation": ev.explanation,
                    "is_sensor_fault": bool(ev.is_sensor_fault),
                }
            )
            severity_counts[ev.severity] = severity_counts.get(ev.severity, 0) + 1
            if ev.is_sensor_fault and row_index is not None:
                sensor_fault_rows.append(row_index)

        # --- Score series (persisted during the run; never invented) ---
        score_note: Optional[str] = None
        stored_series = metrics.get("score_series") or []
        score_rows = list(stored_series)
        has_scores = bool(score_rows)
        if not has_scores:
            # Older runs did not persist a full score series. Surface the
            # flagged-event scores only, and say exactly that.
            score_rows = [
                {
                    "row_index": a["row_index"],
                    "timestamp": a["timestamp"],
                    "score": a["anomaly_score"],
                    "flag": True,
                }
                for a in anomalies
                if a["row_index"] is not None or a["timestamp"]
            ]
            score_note = (
                "This run did not persist a full anomaly score series "
                "(older run format). Showing scores for flagged events only; "
                "run a new analysis to record the complete score curve and threshold."
            )
        if truncated_events:
            score_note = (
                (score_note + " " if score_note else "")
                + f"Overlay capped at the first {_MAX_OVERLAY_EVENTS} anomaly events."
            )

        anomaly_percentage = None
        if total_rows:
            anomaly_percentage = round(100.0 * run.anomaly_count / total_rows, 4)

        return {
            "run_id": run_id,
            "dataset_id": run.dataset_id,
            "dataset_filename": dataset.filename,
            "status": run.status,
            "algorithm": algorithm,
            "model_name": model_name,
            "anomaly_count": run.anomaly_count,
            "anomaly_percentage": anomaly_percentage,
            "total_rows": total_rows,
            "threshold": float(threshold) if threshold is not None else None,
            "has_scores": has_scores,
            "score_note": score_note,
            "severity_counts": severity_counts,
            "has_sensor_faults": bool(sensor_fault_rows),
            "sensor_fault_rows": sensor_fault_rows,
            "anomalies": anomalies,
            "scores": {
                "threshold": float(threshold) if threshold is not None else None,
                "points": len(score_rows),
                "total_rows": total_rows,
                "downsampled": has_scores and len(score_rows) < total_rows,
                "rows": score_rows,
            },
        }


chart_service = ChartService()
