"""Model version route handlers.

Endpoints:
- GET /api/models            (list model versions)
- GET /api/models/{model_id} (model version detail)
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Path

from app.api.deps import DbSession
from app.schemas.model import ModelVersionOut, ModelVersionSummary
from app.services import model_service

router = APIRouter(tags=["models"])


@router.get(
    "/models",
    response_model=dict,
    summary="List model versions",
)
async def list_models(db: DbSession):
    """Return all registered model versions."""
    from app.schemas.common import PaginationMeta

    items = await model_service.list_model_versions(db)
    return {
        "items": [ModelVersionSummary.model_validate(i).model_dump() for i in items],
        "pagination": PaginationMeta(
            page=1, page_size=max(1, len(items)), total=len(items), total_pages=1 if items else 0
        ).model_dump(),
    }


@router.get(
    "/models/{model_id}",
    response_model=ModelVersionOut,
    summary="Get model version detail",
)
async def get_model(db: DbSession, model_id: int = Path(..., gt=0)):
    """Return a single model version by ID."""
    model = await model_service.get_model_version(db, model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model version not found.")
    return model
