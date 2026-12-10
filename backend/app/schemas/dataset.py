"""Dataset-related Pydantic schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_serializer


class DatasetColumnInfo(BaseModel):
    """Information about a single column in a dataset."""

    name: str = Field(..., description="Column name.")
    dtype: str = Field(..., description="Pandas dtype string.")
    missing_count: int = Field(ge=0, description="Number of missing values.")
    is_numeric: bool = Field(..., description="Whether the column is numeric.")


class DatasetCreate(BaseModel):
    """Request to register a dataset (after file upload)."""

    filename: str = Field(..., min_length=1, max_length=255)
    stored_path: str = Field(..., min_length=1, max_length=512)
    row_count: int = Field(ge=0)
    timestamp_column: str = Field(..., min_length=1)
    feature_columns: list[str] = Field(default_factory=list)


class DatasetListItem(BaseModel):
    """Summary of a dataset for listing."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    row_count: int
    timestamp_column: str
    feature_columns: list[str]
    created_at: datetime

    @field_serializer("created_at")
    def _serialize_created_at(self, v: datetime) -> str:
        return v.isoformat() if isinstance(v, datetime) else str(v)


class DatasetOut(BaseModel):
    """Full dataset detail response."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    stored_path: str
    row_count: int
    timestamp_column: str
    feature_columns: list[str]
    created_at: datetime

    @field_serializer("created_at")
    def _serialize_created_at(self, v: datetime) -> str:
        return v.isoformat() if isinstance(v, datetime) else str(v)


class DatasetPreview(BaseModel):
    """Preview of dataset contents (sample rows + column info)."""

    columns: list[DatasetColumnInfo]
    row_count: int
    sample_rows: list[dict]
    timestamp_column: str
    feature_columns: list[str]


class UploadValidationError(BaseModel):
    """A validation error found during CSV upload validation."""

    field: str
    message: str
    code: str


class DatasetInspection(BaseModel):
    """Column categorisation and label statistics for a dataset."""

    dataset_id: int
    timestamp_column: Optional[str]
    timestamp_columns: list[str] = Field(default_factory=list)
    numeric_sensor_columns: list[str] = Field(default_factory=list)
    label_columns: list[str] = Field(default_factory=list)
    normal_count: Optional[int]
    attack_count: Optional[int]
    row_count: int
    columns: list[DatasetColumnInfo]
