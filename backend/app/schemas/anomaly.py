"""Anomaly event Pydantic schemas."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class AnomalyEventOut(BaseModel):
    """A single detected anomaly event."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    analysis_run_id: int
    timestamp: str
    anomaly_score: float
    threshold: float
    severity: str
    feature_values: Optional[dict[str, Any]]


class AnomalyListResponse(BaseModel):
    """Paginated list of anomaly events for a run."""

    run_id: int
    items: list[AnomalyEventOut]
    total: int
