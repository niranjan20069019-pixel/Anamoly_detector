"""Anomaly event service: paginated anomaly listing for a run."""

from __future__ import annotations

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import AnomalyEvent, AnalysisRun
from app.schemas.anomaly import AnomalyEventOut


class AnomalyService:
    async def list_anomalies(
        self,
        db: AsyncSession,
        run_id: int,
        page: int = 1,
        page_size: int = 50,
    ) -> tuple[list[AnomalyEventOut], int]:
        """Return paginated anomaly events for a run, sorted by score desc."""
        run = await db.get(AnalysisRun, run_id)
        if not run:
            raise LookupError(f"Analysis run {run_id} not found.")

        count_q = select(func.count(AnomalyEvent.id)).where(
            AnomalyEvent.analysis_run_id == run_id
        )
        total = (await db.execute(count_q)).scalar_one()

        q = (
            select(AnomalyEvent)
            .where(AnomalyEvent.analysis_run_id == run_id)
            .order_by(AnomalyEvent.anomaly_score.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = (await db.execute(q)).scalars().all()

        items = [
            AnomalyEventOut(
                id=r.id,
                analysis_run_id=r.analysis_run_id,
                timestamp=r.timestamp.isoformat(),
                anomaly_score=r.anomaly_score,
                threshold=r.threshold,
                severity=r.severity,
                category=r.category,
                model_name=r.model_name,
                sensor=r.sensor,
                explanation=r.explanation,
                is_sensor_fault=bool(r.is_sensor_fault),
                feature_values=r.feature_values,
            )
            for r in rows
        ]
        return items, total


anomaly_service = AnomalyService()
