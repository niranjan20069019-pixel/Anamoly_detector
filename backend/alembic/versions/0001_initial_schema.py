"""initial schema

Revision ID: 0001_initial_schema
Revises: 
Create Date: 2026-12-03 11:00:00.000000

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("stored_path", sa.String(length=512), nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("timestamp_column", sa.String(length=100), nullable=False),
        sa.Column(
            "feature_columns",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_datasets_created_at", "datasets", ["created_at"], unique=False
    )

    op.create_table(
        "model_versions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_name", sa.String(length=100), nullable=False),
        sa.Column("algorithm", sa.String(length=50), nullable=False, server_default="lstm_autoencoder"),
        sa.Column("artifact_path", sa.String(length=512), nullable=False),
        sa.Column("scaler_path", sa.String(length=512), nullable=True),
        sa.Column(
            "feature_schema",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default="[]",
        ),
        sa.Column("window_size", sa.Integer(), nullable=True),
        sa.Column("threshold", sa.Float(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_model_versions_created_at", "model_versions", ["created_at"], unique=False
    )
    op.create_index(
        "ix_model_versions_model_name", "model_versions", ["model_name"], unique=False
    )

    op.create_table(
        "analysis_runs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("dataset_id", sa.Integer(), nullable=False),
        sa.Column("model_version_id", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=50), nullable=False, server_default="pending"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("total_rows", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("anomaly_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column(
            "metrics",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.ForeignKeyConstraint(
            ["dataset_id"], ["datasets.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"], ["model_versions.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_analysis_runs_dataset_id", "analysis_runs", ["dataset_id"], unique=False)
    op.create_index(
        "ix_analysis_runs_model_version_id", "analysis_runs", ["model_version_id"], unique=False
    )
    op.create_index("ix_analysis_runs_status", "analysis_runs", ["status"], unique=False)
    op.create_index(
        "ix_analysis_runs_started_at", "analysis_runs", ["started_at"], unique=False
    )

    op.create_table(
        "anomaly_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("analysis_run_id", sa.Integer(), nullable=False),
        sa.Column(
            "timestamp", sa.DateTime(timezone=True), nullable=False
        ),
        sa.Column("anomaly_score", sa.Float(), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("severity", sa.String(length=20), nullable=False, server_default="medium"),
        sa.Column(
            "feature_values",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.ForeignKeyConstraint(
            ["analysis_run_id"], ["analysis_runs.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_anomaly_events_analysis_run_id", "anomaly_events", ["analysis_run_id"], unique=False
    )
    op.create_index(
        "ix_anomaly_events_timestamp", "anomaly_events", ["timestamp"], unique=False
    )
    op.create_index(
        "ix_anomaly_events_score", "anomaly_events", ["anomaly_score"], unique=False
    )
    op.create_index(
        "ix_anomaly_events_run_timestamp",
        "anomaly_events",
        ["analysis_run_id", "timestamp"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_anomaly_events_run_timestamp", table_name="anomaly_events")
    op.drop_index("ix_anomaly_events_score", table_name="anomaly_events")
    op.drop_index("ix_anomaly_events_timestamp", table_name="anomaly_events")
    op.drop_index("ix_anomaly_events_analysis_run_id", table_name="anomaly_events")
    op.drop_table("anomaly_events")
    op.drop_index("ix_analysis_runs_started_at", table_name="analysis_runs")
    op.drop_index("ix_analysis_runs_status", table_name="analysis_runs")
    op.drop_index("ix_analysis_runs_model_version_id", table_name="analysis_runs")
    op.drop_index("ix_analysis_runs_dataset_id", table_name="analysis_runs")
    op.drop_table("analysis_runs")
    op.drop_index("ix_model_versions_model_name", table_name="model_versions")
    op.drop_index("ix_model_versions_created_at", table_name="model_versions")
    op.drop_table("model_versions")
    op.drop_index("ix_datasets_created_at", table_name="datasets")
    op.drop_table("datasets")
