"""Model version service: list and get model versions."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import ModelVersion
from app.schemas.model import ModelVersionOut


class ModelService:
    async def list_model_versions(self, db: AsyncSession) -> list[ModelVersion]:
        """Return all model versions, newest first."""
        q = select(ModelVersion).order_by(ModelVersion.created_at.desc())
        return (await db.execute(q)).scalars().all()

    async def get_model_version(
        self, db: AsyncSession, model_id: int
    ) -> Optional[ModelVersion]:
        """Return a single model version by ID."""
        return await db.get(ModelVersion, model_id)


model_service = ModelService()
