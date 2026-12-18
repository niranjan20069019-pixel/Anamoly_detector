"""Visualization / chart Pydantic schemas.

Responses for the intelligent chart engine:
- DatasetVisualization: dataset-level chart payload (series, sensor stats,
  scale analysis, data-quality notes, runs for the dataset, and the
  recommended chart type with an explanation).
- RunVisualization: model-run overlay payload (aligned anomaly events,
  anomaly score series with the decision threshold, severity summary).
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class SensorSummaryOut(BaseModel):
    name: str
    count: int
    missing: int
    min: float
    max: float
    mean: float
    std: float
    median: float
    mad: float
    normal_low: float
    normal_high: float
    range: float
    variability: float
    max_robust_z: float
    level_shift_z: float
    rel_range: float
    extreme_rows: int
    scale_group: int


class ScaleAnalysisOut(BaseModel):
    mixed_scales: bool
    max_ratio: float
    scale_groups: int


class DataQualityOut(BaseModel):
    invalid_timestamp_rows: int = 0
    duplicate_timestamp_rows: int = 0
    constant_columns: list[str] = Field(default_factory=list)
    sampling_freq_seconds: Optional[float] = None
    sampling_irregular: bool = False
    notes: list[str] = Field(default_factory=list)


class DatasetRunSummary(BaseModel):
    """A run of a dataset, as listed inside the visualization payload."""

    id: int
    dataset_id: int
    status: str
    stage: Optional[str] = None
    algorithm: Optional[str] = None
    model_name: Optional[str] = None
    anomaly_count: int = 0
    threshold: Optional[float] = None
    has_scores: bool = False
    completed_at: Optional[str] = None


class ChartRecommendationOut(BaseModel):
    chart_type: str
    label: str
    reason: str
    reasons: list[str] = Field(default_factory=list)
    primary_sensors: list[str] = Field(default_factory=list)
    available_types: list[dict[str, Any]] = Field(default_factory=list)
    label_note: Optional[str] = None
    model_note: Optional[str] = None


class LabelInfoOut(BaseModel):
    present: bool = False
    column: Optional[str] = None
    normal_count: Optional[int] = None
    attack_count: Optional[int] = None


class SeriesOut(BaseModel):
    timestamp_column: Optional[str] = None
    points: int = 0
    total_rows: int = 0
    downsampled: bool = False
    rows: list[dict] = Field(default_factory=list)


class DatasetVisualization(BaseModel):
    dataset_id: int
    filename: str
    row_count: int
    timestamp_column: Optional[str] = None
    feature_columns: list[str] = Field(default_factory=list)
    sensors: list[SensorSummaryOut] = Field(default_factory=list)
    primary_sensors: list[str] = Field(default_factory=list)
    anomalous_sensors: list[str] = Field(default_factory=list)
    scale: ScaleAnalysisOut
    label: LabelInfoOut
    quality: DataQualityOut
    series: SeriesOut
    runs: list[DatasetRunSummary] = Field(default_factory=list)
    latest_run_id: Optional[int] = None
    recommendation: ChartRecommendationOut


class AlignedAnomalyOut(BaseModel):
    """An anomaly event aligned to its dataset row."""

    row_index: Optional[int] = None
    timestamp: str
    anomaly_score: float
    threshold: float
    severity: str
    category: str
    model_name: Optional[str] = None
    sensor: Optional[str] = None
    explanation: Optional[str] = None
    is_sensor_fault: bool = False


class ScoreSeriesOut(BaseModel):
    threshold: Optional[float] = None
    points: int = 0
    total_rows: int = 0
    downsampled: bool = False
    rows: list[dict] = Field(default_factory=list)


class RunVisualization(BaseModel):
    run_id: int
    dataset_id: int
    dataset_filename: str
    status: str
    algorithm: Optional[str] = None
    model_name: Optional[str] = None
    anomaly_count: int = 0
    anomaly_percentage: Optional[float] = None
    total_rows: int = 0
    threshold: Optional[float] = None
    has_scores: bool = False
    score_note: Optional[str] = None
    severity_counts: dict[str, int] = Field(default_factory=dict)
    has_sensor_faults: bool = False
    sensor_fault_rows: list[int] = Field(default_factory=list)
    anomalies: list[AlignedAnomalyOut] = Field(default_factory=list)
    scores: ScoreSeriesOut
