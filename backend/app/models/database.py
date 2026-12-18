"""SQLAlchemy database models.

Defines the core domain tables:
- datasets
- model_versions
- analysis_runs
- anomaly_events

Compatible with both SQLite (development) and PostgreSQL (production).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base declarative class for all models."""


class Dataset(Base):
    """Uploaded time-series dataset."""

    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_path: Mapped[str] = mapped_column(String(512), nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    timestamp_column: Mapped[str] = mapped_column(String(100), nullable=False)
    feature_columns: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    analysis_runs: Mapped[list["AnalysisRun"]] = relationship(
        "AnalysisRun", back_populates="dataset", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_datasets_created_at", "created_at"),
    )


class ModelVersion(Base):
    """Saved model artifact metadata."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(50), nullable=False, default="lstm_autoencoder")
    artifact_path: Mapped[str] = mapped_column(String(512), nullable=False)
    scaler_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    feature_schema: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    window_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    threshold: Mapped[float | None] = mapped_column(Float, nullable=True)
    metadata_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    analysis_runs: Mapped[list["AnalysisRun"]] = relationship(
        "AnalysisRun", back_populates="model_version"
    )

    __table_args__ = (
        Index("ix_model_versions_created_at", "created_at"),
        Index("ix_model_versions_model_name", "model_name"),
    )


class AnalysisRun(Base):
    """A single analysis execution linking a dataset to a model version."""

    __tablename__ = "analysis_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_version_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("model_versions.id", ondelete="SET NULL"), nullable=True, index=True
    )
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="pending")
    # Stage-level progress for frontend polling
    stage: Mapped[str | None] = mapped_column(String(80), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    anomaly_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # Dataset profiling results (populated before model selection)
    profile_result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # Intelligent model selection result
    model_selection: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    dataset: Mapped["Dataset"] = relationship("Dataset", back_populates="analysis_runs")
    model_version: Mapped[ModelVersion | None] = relationship(
        "ModelVersion", back_populates="analysis_runs"
    )
    anomaly_events: Mapped[list["AnomalyEvent"]] = relationship(
        "AnomalyEvent", back_populates="analysis_run", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_analysis_runs_status", "status"),
        Index("ix_analysis_runs_started_at", "started_at"),
    )


class AnomalyEvent(Base):
    """A detected anomaly event from an analysis run."""

    __tablename__ = "anomaly_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_run_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("analysis_runs.id", ondelete="CASCADE"), nullable=False, index=True
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    # Severity: NORMAL / WARNING / CRITICAL / SENSOR FAULT CANDIDATE
    severity: Mapped[str] = mapped_column(String(30), nullable=False, default="WARNING")
    # Detailed category from assessment engine
    category: Mapped[str] = mapped_column(String(50), nullable=False, default="WARNING")
    # Model(s) that detected this anomaly
    model_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    # Responsible sensor (if identified)
    sensor: Mapped[str | None] = mapped_column(String(100), nullable=True)
    # Explanation text
    explanation: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    # Sensor values at this timestamp
    feature_values: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    # Whether this was flagged as a sensor fault
    is_sensor_fault: Mapped[bool] = mapped_column(Integer, nullable=False, default=0)

    analysis_run: Mapped["AnalysisRun"] = relationship("AnalysisRun", back_populates="anomaly_events")

    __table_args__ = (
        Index("ix_anomaly_events_run_timestamp", "analysis_run_id", "timestamp"),
        Index("ix_anomaly_events_score", "anomaly_score"),
    )
