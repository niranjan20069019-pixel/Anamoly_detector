"""Explanation and incident report route handlers.

Endpoints:
- GET /api/explanation/{run_id}   — data-driven explanations for all anomalies
- GET /api/reports/{run_id}/incident-report  — downloadable TXT incident report

All reasoning is produced by the rule-based AnomalyExplanationEngine from the
actual sensor data; no external LLM or API key is required.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Path
from fastapi.responses import StreamingResponse
from sqlalchemy import select

logger = logging.getLogger(__name__)

from app.api.deps import DbSession
from app.models.database import AnalysisRun, AnomalyEvent, Dataset, ModelVersion
from app.schemas.explanation import (
    AnomalyExplanationOut,
    AnomalyWithExplanation,
    ExplanationRunResponse,
    IncidentReportMeta,
)
from app.services import ml_service
from app.services.explanation_service import explanation_engine

router = APIRouter(tags=["explanation"])


def _as_iso(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


async def _load_run_dataframe(db: DbSession, run: AnalysisRun):
    """Load the scoring dataframe for a run, if the dataset file exists."""
    dataset = await db.get(Dataset, run.dataset_id)
    if not dataset or not dataset.stored_path:
        return None, None
    import os
    if not os.path.exists(dataset.stored_path):
        return dataset, None
    try:
        df, _meta = ml_service.MLService().load_dataset(
            stored_path=dataset.stored_path,
            timestamp_column=dataset.timestamp_column,
            feature_columns=dataset.feature_columns,
        )
        return dataset, df
    except Exception:
        return dataset, None


async def _generate_explanations(
    db: DbSession,
    run: AnalysisRun,
    events: list[AnomalyEvent],
    df: Optional[Any],
) -> list[AnomalyWithExplanation]:
    """Generate (or reuse) explanations for every anomaly event."""
    dataset = await db.get(Dataset, run.dataset_id) if run else None
    feature_columns = dataset.feature_columns if dataset else []
    timestamp_column = dataset.timestamp_column if dataset else "timestamp"

    # Map each event to its row index in df for baseline windowing.
    row_index_by_ts: dict[str, int] = {}
    if df is not None and timestamp_column in df.columns:
        try:
            ts_col = df[timestamp_column]
            for i, ts in enumerate(ts_col.astype(str)):
                row_index_by_ts[ts] = i
        except Exception:
            row_index_by_ts = {}

    results: list[AnomalyWithExplanation] = []
    for ev in events:
        event_dict = {
            "timestamp": _as_iso(ev.timestamp),
            "anomaly_score": ev.anomaly_score,
            "threshold": ev.threshold,
            "severity": ev.severity,
            "category": ev.category,
            "sensor": ev.sensor,
            "is_sensor_fault": bool(ev.is_sensor_fault),
            "feature_values": ev.feature_values or {},
        }
        row_idx = row_index_by_ts.get(str(ev.timestamp))
        detail: Optional[AnomalyExplanationOut] = None
        if df is not None:
            try:
                expl = explanation_engine.explain_event(
                    event=event_dict,
                    df=df,
                    feature_columns=list(feature_columns),
                    timestamp_column=timestamp_column,
                    row_idx=row_idx,
                    sibling_events=[e for e in events if e.id != ev.id],
                )
                detail = AnomalyExplanationOut(
                    pattern=expl.pattern,
                    pattern_confidence=expl.pattern_confidence,
                    observed=expl.observed,
                    abnormal=expl.abnormal,
                    difference=expl.difference,
                    statistical_evidence=expl.statistical_evidence,
                    possible_reasons=expl.possible_reasons,
                    investigate_sensors=expl.investigate_sensors,
                    additional_evidence=expl.additional_evidence,
                    recommendations=expl.recommendations,
                    affected_sensor=expl.affected_sensor,
                    observed_value=expl.observed_value,
                    baseline_value=expl.baseline_value,
                    deviation=expl.deviation,
                    direction=expl.direction,
                    narrative=expl.narrative,
                )
            except Exception:
                detail = None

        # Persist a short explanation on the event if none exists yet.
        if not ev.explanation and detail:
            ev.explanation = (
                f"{detail.pattern} — {detail.observed} {detail.abnormal} "
                f"{detail.possible_reasons}"
            )[:1000]
            db.add(ev)

        results.append(
            AnomalyWithExplanation(
                id=ev.id,
                timestamp=_as_iso(ev.timestamp),
                anomaly_score=ev.anomaly_score,
                threshold=ev.threshold,
                severity=ev.severity,
                category=ev.category,
                model_name=ev.model_name,
                sensor=ev.sensor,
                is_sensor_fault=bool(ev.is_sensor_fault),
                feature_values=ev.feature_values,
                explanation=ev.explanation,
                explanation_detail=detail,
            )
        )
    return results


def _severity_buckets(events: list[AnomalyWithExplanation]) -> tuple[int, int]:
    critical = sum(1 for e in events if str(e.severity).upper() == "CRITICAL")
    warning = sum(1 for e in events if str(e.severity).upper() == "WARNING")
    return critical, warning


def _sensors_affected(events: list[AnomalyWithExplanation]) -> list[str]:
    seen: list[str] = []
    for e in events:
        if e.sensor and e.sensor not in seen:
            seen.append(e.sensor)
    return seen


@router.get(
    "/explanation/{run_id}",
    response_model=ExplanationRunResponse,
    summary="Get data-driven anomaly explanations for a run",
)
async def get_explanations(
    db: DbSession,
    run_id: int = Path(..., gt=0, description="Analysis run ID."),
):
    """Return a per-anomaly explanation for every anomaly in a completed run."""
    run = await db.get(AnalysisRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Analysis run not found.")

    q = (
        select(AnomalyEvent)
        .where(AnomalyEvent.analysis_run_id == run_id)
        .order_by(AnomalyEvent.anomaly_score.desc())
    )
    events = (await db.execute(q)).scalars().all()

    dataset, df = await _load_run_dataframe(db, run)
    try:
        with_explanations = await _generate_explanations(db, run, events, df)
    except Exception as exc:  # never fail the whole endpoint on explanation issues
        logger.exception("Explanation generation failed for run %d: %s", run_id, exc)
        with_explanations = [
            AnomalyWithExplanation(
                id=ev.id,
                timestamp=_as_iso(ev.timestamp),
                anomaly_score=ev.anomaly_score,
                threshold=ev.threshold,
                severity=ev.severity,
                category=ev.category,
                model_name=ev.model_name,
                sensor=ev.sensor,
                is_sensor_fault=bool(ev.is_sensor_fault),
                feature_values=ev.feature_values,
                explanation=ev.explanation,
                explanation_detail=None,
            )
            for ev in events
        ]
    await db.commit()

    critical, warning = _severity_buckets(with_explanations)
    # model_version is a relationship not loaded by db.get(); avoid async
    # lazy-load access. Prefer the algorithm recorded in run metrics.
    model_used = None
    if run.model_version_id:
        try:
            mv = await db.get(ModelVersion, run.model_version_id)
            model_used = mv.model_name if mv else None
        except Exception:
            model_used = None
    algorithm = (run.metrics or {}).get("algorithm") if run.metrics else None

    return ExplanationRunResponse(
        run_id=run.id,
        dataset_filename=dataset.filename if dataset else "unknown",
        algorithm=algorithm or model_used,
        analysis_timestamp=_as_iso(run.completed_at or run.started_at),
        total_rows=run.total_rows,
        anomaly_count=run.anomaly_count,
        critical_count=critical,
        warning_count=warning,
        sensors_affected=_sensors_affected(with_explanations),
        anomalies=with_explanations,
    )


def _build_incident_report_text(
    run: AnalysisRun,
    dataset: Optional[Dataset],
    anomalies: list[AnomalyWithExplanation],
    meta: IncidentReportMeta,
) -> str:
    """Build the full TXT incident report (sections A–F)."""
    lines: list[str] = []

    total_rows = run.total_rows or 0
    anomaly_count = run.anomaly_count or len(anomalies)
    normal_count = total_rows - anomaly_count
    anomaly_pct = (anomaly_count / total_rows * 100) if total_rows else 0.0
    critical, warning = _severity_buckets(anomalies)
    sensors = _sensors_affected(anomalies)

    metrics = run.metrics or {}
    algorithm = metrics.get("algorithm") or (
        run.model_version.model_name if run.model_version else "unknown"
    )
    model_selection = metrics.get("model_selection") or {}
    profile = metrics.get("dataset_profile") or {}

    # ------------------------------------------------------------------ A. Header
    lines.append("=" * 72)
    lines.append("TSAD — TIME SERIES ANOMALY DETECTOR")
    lines.append("ANOMALY INVESTIGATION REPORT")
    lines.append("=" * 72)
    lines.append("")
    lines.append(f"Report ID        : {meta.report_id}")
    lines.append(f"Dataset name     : {meta.dataset_name}")
    lines.append(f"Analysis run ID  : {meta.analysis_run_id}")
    lines.append(f"Analysis timestamp: {meta.analysis_timestamp or '—'}")
    lines.append(f"Report generated : {meta.generated_at}")
    lines.append(f"Total records analyzed : {meta.total_records_analyzed}")
    lines.append(f"Total anomalies detected : {meta.total_anomalies_detected}")
    lines.append(f"Models used      : {', '.join(meta.models_used) if meta.models_used else algorithm}")
    if model_selection.get("selected_algorithm"):
        lines.append(f"Selected algorithm: {model_selection['selected_algorithm']}")
    if profile:
        lines.append(f"Dataset rows     : {profile.get('n_rows', total_rows)}")
        lines.append(f"Dataset features : {profile.get('n_numeric_features', '—')}")
        lines.append(f"Univariate       : {profile.get('is_univariate', '—')}")
    lines.append("")

    # ---------------------------------------------------------------- B. Summary
    lines.append("-" * 72)
    lines.append("B. ANALYSIS SUMMARY")
    lines.append("-" * 72)
    lines.append("")
    status = run.status or "completed"
    lines.append(f"Overall dataset status: {status.upper()}")
    lines.append(f"Normal observation count: {normal_count}")
    lines.append(f"Anomaly observation count: {anomaly_count}")
    lines.append(f"Anomaly percentage: {anomaly_pct:.2f}%")
    lines.append(f"Critical anomaly count: {critical}")
    lines.append(f"Warning anomaly count: {warning}")
    lines.append(f"Sensors affected: {', '.join(sensors) if sensors else '—'}")
    lines.append("")
    if metrics.get("threshold") is not None:
        lines.append(f"Detection threshold: {metrics['threshold']:.4f}")
    if metrics.get("duration_seconds") is not None:
        lines.append(f"Analysis duration: {metrics['duration_seconds']:.2f}s")
    lines.append("")

    # ------------------------------------------------------------- C. Anomalies
    lines.append("-" * 72)
    lines.append("C. DETECTED ANOMALIES")
    lines.append("-" * 72)
    lines.append("")
    if not anomalies:
        lines.append("No anomalies were detected in this run.")
        lines.append("")
    for i, a in enumerate(anomalies, start=1):
        fv = a.feature_values or {}
        lines.append(f"Anomaly #{i}")
        lines.append(f"  Timestamp          : {a.timestamp}")
        lines.append(f"  Sensor name        : {a.sensor or '—'}")
        lines.append(f"  Observed value     : {fv.get(a.sensor) if a.sensor else '—'}")
        detail = a.explanation_detail
        baseline_txt = (
            f"{detail.baseline_value:.4g}" if detail and detail.baseline_value is not None else "—"
        )
        lines.append(f"  Expected/baseline  : {baseline_txt}")
        lines.append(f"  Anomaly score      : {a.anomaly_score:.4f}")
        lines.append(f"  Threshold          : {a.threshold:.4f}")
        lines.append(f"  Detection model    : {a.model_name or algorithm}")
        lines.append(f"  Severity           : {a.severity}")
        lines.append(f"  Anomaly pattern    : {detail.pattern if detail else '—'}")
        lines.append(f"  Category           : {a.category}")
        lines.append("")

    # ------------------------------------------------------------- D. Reasons
    lines.append("-" * 72)
    lines.append("D. REASON BEHIND THE ANOMALY")
    lines.append("-" * 72)
    lines.append("")
    if not anomalies:
        lines.append("N/A — no anomalies detected.")
        lines.append("")
    for i, a in enumerate(anomalies, start=1):
        detail = a.explanation_detail
        lines.append(f"Anomaly #{i} — {a.timestamp}  ({a.severity})")
        if detail:
            lines.append(f"  1. What was observed? {detail.observed}")
            lines.append(f"  2. What makes this observation abnormal? {detail.abnormal}")
            lines.append(f"  3. How does it differ from surrounding behaviour? {detail.difference}")
            lines.append(f"  4. Statistical evidence: {detail.statistical_evidence}")
            lines.append(f"  5. Possible technical reasons: {detail.possible_reasons}")
            inv = ", ".join(detail.investigate_sensors) if detail.investigate_sensors else "the affected sensor only"
            lines.append(f"  6. Sensors/variables to investigate: {inv}")
            lines.append(f"  7. Additional evidence to confirm root cause: {detail.additional_evidence}")
        else:
            lines.append("  No detailed explanation available for this anomaly.")
            expl = a.explanation or ""
            if expl:
                lines.append(f"  Summary: {expl}")
        lines.append("")

    # ------------------------------------------------------------- E. Actions
    lines.append("-" * 72)
    lines.append("E. RECOMMENDED ACTIONS")
    lines.append("-" * 72)
    lines.append("")
    if not anomalies:
        lines.append("No anomalies detected — continue routine monitoring.")
        lines.append("")
    for i, a in enumerate(anomalies, start=1):
        detail = a.explanation_detail
        lines.append(f"Anomaly #{i} — {a.timestamp}  ({a.severity})")
        if detail and detail.recommendations:
            for rec in detail.recommendations:
                lines.append(f"  - {rec}")
        else:
            lines.append("  - Inspect the affected sensor.")
            lines.append("  - Compare readings with related sensors.")
            lines.append("  - Continue monitoring if isolated and low severity.")
        lines.append("")

    # ------------------------------------------------------------- F. Conclusion
    lines.append("-" * 72)
    lines.append("F. FINAL CONCLUSION")
    lines.append("-" * 72)
    lines.append("")
    patterns: dict[str, int] = {}
    for a in anomalies:
        p = (a.explanation_detail.pattern if a.explanation_detail else "Unknown")
        patterns[p] = patterns.get(p, 0) + 1
    dominant = max(patterns, key=patterns.get) if patterns else "—"

    lines.append("Main anomalies observed:")
    if anomalies:
        for i, a in enumerate(anomalies[:5], start=1):
            pat = (a.explanation_detail.pattern if a.explanation_detail else "—")
            sensor = a.sensor or "—"
            lines.append(
                f"  {i}. {a.timestamp} — {sensor} — {a.severity} — {pat}"
            )
        if len(anomalies) > 5:
            lines.append(f"     ... and {len(anomalies) - 5} more anomaly(ies).")
    else:
        lines.append("  None — no anomalies detected in this run.")
    lines.append("")
    lines.append(f"Most affected sensor(s): {', '.join(sensors) if sensors else '—'}")
    lines.append(f"Dominant anomaly pattern: {dominant}")
    lines.append("")
    lines.append("Potential operational concerns:")
    if critical:
        lines.append(
            f"  - {critical} critical anomaly(ies) require immediate operator attention."
        )
    if warning:
        lines.append(
            f"  - {warning} warning anomaly(ies) should be reviewed before the next shift."
        )
    if not critical and not warning and anomalies:
        lines.append("  - Anomalies detected are below critical threshold; monitor trend.")
    if not anomalies:
        lines.append("  - No operational concerns flagged by this analysis run.")
    lines.append("")
    lines.append("Recommended next steps:")
    lines.append("  1. Review each anomaly explanation in Section D with the shift engineer.")
    lines.append("  2. Inspect affected sensors and cross-check with related variables.")
    lines.append("  3. Verify calibration and signal integrity for persistently abnormal sensors.")
    lines.append("  4. Correlate findings with operator logs and maintenance records.")
    lines.append("  5. Escalate critical anomalies according to site incident procedure.")
    lines.append("")
    lines.append("Important note:")
    lines.append(
        "  Anomaly detection identifies unusual behaviour in the sensor data. The "
        "possible root causes and technical reasons presented in this report are "
        "data-driven hypotheses derived from statistical patterns; they require "
        "verification through engineering inspection and do not, by themselves, "
        "confirm a specific component failure."
    )
    lines.append("")
    lines.append("=" * 72)
    lines.append("END OF REPORT")
    lines.append("=" * 72)
    lines.append("")
    return "\n".join(lines)


@router.get(
    "/reports/{run_id}/incident-report",
    summary="Download a TXT incident report for a run",
)
async def download_incident_report(
    db: DbSession,
    run_id: int = Path(..., gt=0, description="Analysis run ID."),
):
    """Generate and stream a complete TXT incident report for a completed run."""
    run = await db.get(AnalysisRun, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Analysis run not found.")

    q = (
        select(AnomalyEvent)
        .where(AnomalyEvent.analysis_run_id == run_id)
        .order_by(AnomalyEvent.anomaly_score.desc())
    )
    events = (await db.execute(q)).scalars().all()

    dataset, df = await _load_run_dataframe(db, run)
    try:
        anomalies = await _generate_explanations(db, run, events, df)
    except Exception as exc:
        logger.exception("Explanation generation failed for report run %d: %s", run_id, exc)
        anomalies = []
    await db.commit()

    # Report ID: stable hash of run id + anomaly count + completed time.
    raw = f"{run.id}-{run.anomaly_count}-{_as_iso(run.completed_at)}".encode()
    report_id = f"TSAD-{sha256(raw).hexdigest()[:12].upper()}"

    model_used = None
    if run.model_version_id:
        try:
            mv = await db.get(ModelVersion, run.model_version_id)
            model_used = mv.model_name if mv else None
        except Exception:
            model_used = None
    algorithm = (run.metrics or {}).get("algorithm") if run.metrics else None
    models_used = [m for m in [algorithm, model_used] if m]
    seen_models: list[str] = []
    for m in models_used:
        if m and m not in seen_models:
            seen_models.append(m)

    meta = IncidentReportMeta(
        report_id=report_id,
        dataset_name=dataset.filename if dataset else "unknown",
        analysis_run_id=run.id,
        analysis_timestamp=_as_iso(run.completed_at or run.started_at),
        total_records_analyzed=run.total_rows,
        total_anomalies_detected=run.anomaly_count or len(anomalies),
        models_used=seen_models,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )

    report_text = _build_incident_report_text(run, dataset, anomalies, meta)
    ts_stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"TSAD_Anomaly_Report_{ts_stamp}.txt"

    return StreamingResponse(
        iter([report_text]),
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        },
    )
