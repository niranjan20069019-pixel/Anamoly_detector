"""Analysis run Pydantic schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_serializer


def _serialize_dt(v) -> Optional[str]:
    return v.isoformat() if isinstance(v, datetime) else v


class AnalysisRunCreate(BaseModel):
    """Request to start an analysis run."""

    dataset_id: int = Field(gt=0, description="ID of the dataset to analyze.")
    model_version_id: Optional[int] = Field(
        None, gt=0, description="ID of the model version to use. If omitted, a default model is selected."
    )
    algorithm: Optional[str] = Field(
        "lstm_autoencoder",
        description="Detection algorithm: lstm_autoencoder, isolation_forest, robust_zscore, usad, ensemble.",
    )


class AnalysisRunUpdate(BaseModel):
    """Internal update to an analysis run's status/results."""

    status: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    total_rows: Optional[int] = None
    anomaly_count: Optional[int] = None
    duration_seconds: Optional[float] = None
    metrics: Optional[dict[str, Any]] = None


class AnalysisRunResponse(BaseModel):
    """Analysis run response envelope."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    model_version_id: Optional[int]
    status: str
    stage: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    total_rows: int
    anomaly_count: int
    duration_seconds: Optional[float]
    metrics: Optional[dict[str, Any]]
    profile_result: Optional[dict[str, Any]] = None
    model_selection: Optional[dict[str, Any]] = None

    @field_serializer("started_at", "completed_at")
    def _serialize_dt(self, v) -> Optional[str]:
        return _serialize_dt(v)


class AnalysisListItem(BaseModel):
    """Summary of an analysis run for listing."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    dataset_filename: str
    model_version_id: Optional[int]
    model_name: Optional[str]
    status: str
    stage: Optional[str] = None
    anomaly_count: int
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    @field_serializer("started_at", "completed_at")
    def _serialize_dt(self, v) -> Optional[str]:
        return _serialize_dt(v)


class AnalysisRunDetail(BaseModel):
    """Full analysis run detail including linked dataset/model info."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int
    dataset_filename: str
    model_version_id: Optional[int]
    model_name: Optional[str]
    status: str
    stage: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    total_rows: int
    anomaly_count: int
    duration_seconds: Optional[float]
    metrics: Optional[dict[str, Any]]
    profile_result: Optional[dict[str, Any]] = None
    model_selection: Optional[dict[str, Any]] = None

    @field_serializer("started_at", "completed_at")
    def _serialize_dt(self, v) -> Optional[str]:
        return _serialize_dt(v)
