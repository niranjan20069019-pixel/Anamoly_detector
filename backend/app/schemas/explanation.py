"""Explanation and incident-report Pydantic schemas."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class AnomalyExplanationOut(BaseModel):
    """Structured, data-driven explanation for a single anomaly."""

    model_config = ConfigDict(from_attributes=True)

    pattern: str
    pattern_confidence: float
    observed: str
    abnormal: str
    difference: str
    statistical_evidence: str
    possible_reasons: str
    investigate_sensors: list[str] = []
    additional_evidence: str = ""
    recommendations: list[str] = []
    affected_sensor: Optional[str] = None
    observed_value: Optional[float] = None
    baseline_value: Optional[float] = None
    deviation: Optional[float] = None
    direction: Optional[str] = None
    narrative: str = ""


class AnomalyWithExplanation(BaseModel):
    """An anomaly event paired with its generated explanation."""

    id: int
    timestamp: str
    anomaly_score: float
    threshold: float
    severity: str
    category: str = "WARNING"
    model_name: Optional[str] = None
    sensor: Optional[str] = None
    is_sensor_fault: bool = False
    feature_values: Optional[dict[str, Any]] = None
    explanation: Optional[str] = None
    explanation_detail: Optional[AnomalyExplanationOut] = None


class ExplanationRunResponse(BaseModel):
    """Explanations for all anomalies of a run."""

    model_config = ConfigDict(from_attributes=True)

    run_id: int
    dataset_filename: str
    algorithm: Optional[str] = None
    analysis_timestamp: Optional[str] = None
    total_rows: int
    anomaly_count: int
    critical_count: int
    warning_count: int
    sensors_affected: list[str] = []
    anomalies: list[AnomalyWithExplanation] = []


# --- Incident report metadata -------------------------------------------

class IncidentReportMeta(BaseModel):
    """Metadata describing a generated incident report."""

    report_id: str
    dataset_name: str
    analysis_run_id: int
    analysis_timestamp: Optional[str] = None
    total_records_analyzed: int
    total_anomalies_detected: int
    models_used: list[str] = []
    generated_at: str

