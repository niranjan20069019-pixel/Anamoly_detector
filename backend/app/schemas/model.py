"""Model version Pydantic schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_serializer


def _serialize_dt(v) -> Optional[str]:
    return v.isoformat() if isinstance(v, datetime) else v


class ModelVersionOut(BaseModel):
    """Full model version detail response."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    model_name: str
    algorithm: str
    artifact_path: str
    scaler_path: Optional[str]
    feature_schema: list[str]
    window_size: Optional[int]
    threshold: Optional[float]
    metadata_path: Optional[str]
    created_at: datetime

    @field_serializer("created_at")
    def _serialize_created_at(self, v) -> str:
        return _serialize_dt(v)


class ModelVersionSummary(BaseModel):
    """Summary of a model version for listing."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    model_name: str
    algorithm: str
    feature_schema: list[str]
    window_size: Optional[int]
    threshold: Optional[float]
    metadata_path: Optional[str]
    created_at: datetime

    @field_serializer("created_at")
    def _serialize_created_at(self, v) -> str:
        return _serialize_dt(v)
