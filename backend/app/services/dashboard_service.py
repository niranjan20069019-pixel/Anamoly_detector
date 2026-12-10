"""Dashboard service: aggregate statistics for the dashboard."""

from __future__ import annotations

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import AnalysisRun, AnomalyEvent, Dataset, ModelVersion


class DashboardService:
    async def get_stats(self, db: AsyncSession) -> dict:
        """Return aggregate dashboard statistics."""
        total_datasets = (await db.execute(select(func.count(Dataset.id)))).scalar_one()
        total_runs = (await db.execute(select(func.count(AnalysisRun.id)))).scalar_one()
        total_anomalies = (
            await db.execute(select(func.count(AnomalyEvent.id)))
        ).scalar_one()

        # Recent activity: last 5 runs
        recent_q = (
            select(AnalysisRun, Dataset.filename.label("dataset_filename"))
            .join(Dataset, AnalysisRun.dataset_id == Dataset.id)
            .order_by(AnalysisRun.started_at.desc().nullslast())
            .limit(5)
        )
        recent_rows = (await db.execute(recent_q)).all()
        recent = [
            {
                "id": r.AnalysisRun.id,
                "dataset_filename": r.dataset_filename,
                "status": r.AnalysisRun.status,
                "anomaly_count": r.AnalysisRun.anomaly_count,
                "started_at": r.AnalysisRun.started_at.isoformat()
                if r.AnalysisRun.started_at
                else None,
            }
            for r in recent_rows
        ]

        # Anomaly distribution by severity
        sev_q = (
            select(AnomalyEvent.severity, func.count(AnomalyEvent.id))
            .group_by(AnomalyEvent.severity)
        )
        sev_rows = (await db.execute(sev_q)).all()
        distribution = {r[0]: r[1] for r in sev_rows}

        # Runs by status
        status_q = (
            select(AnalysisRun.status, func.count(AnalysisRun.id))
            .group_by(AnalysisRun.status)
        )
        status_rows = (await db.execute(status_q)).all()
        runs_by_status = {r[0]: r[1] for r in status_rows}

        return {
            "total_datasets": total_datasets,
            "total_analysis_runs": total_runs,
            "total_anomalies": total_anomalies,
            "recent_activity": recent,
            "anomaly_distribution": distribution,
            "runs_by_status": runs_by_status,
        }


dashboard_service = DashboardService()
