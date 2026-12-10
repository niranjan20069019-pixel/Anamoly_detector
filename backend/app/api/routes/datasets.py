"""Dataset route handlers.

Endpoints:
- POST   /api/datasets/upload
- GET    /api/datasets
- GET    /api/datasets/{dataset_id}
- DELETE /api/datasets/{dataset_id}

Business logic is delegated to app.services.dataset_service.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status

from app.api.deps import DbSession
from app.core.config import settings
from app.schemas.common import PaginationMeta
from app.schemas.dataset import (
    DatasetCreate,
    DatasetInspection,
    DatasetListItem,
    DatasetOut,
    DatasetPreview,
    UploadValidationError,
)
from app.services import dataset_service

router = APIRouter(tags=["datasets"])


@router.post(
    "/datasets/upload",
    status_code=status.HTTP_201_CREATED,
    response_model=DatasetOut,
    summary="Upload and validate a CSV time-series dataset",
)
async def upload_dataset(
    db: DbSession,
    file: UploadFile = File(..., description="CSV file to upload."),
    timestamp_column: str = Form("timestamp", description="Name of the timestamp column."),
    feature_columns: Optional[str] = Form(
        None, description="Comma-separated list of feature column names."
    ),
):
    """Upload a CSV file, validate it, store it, and register the dataset.

    The file is saved to the configured upload directory with a safe
    server-generated filename. Validation is performed before the dataset
    is persisted.
    """
    # Resolve feature columns
    features: Optional[list[str]] = None
    if feature_columns:
        features = [c.strip() for c in feature_columns.split(",") if c.strip()]

    try:
        dataset = await dataset_service.create_dataset(
            db=db,
            upload_file=file,
            timestamp_column=timestamp_column,
            feature_columns=features,
            upload_dir=settings.upload_dir,
            max_upload_mb=settings.max_upload_mb,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    return dataset


@router.get(
    "/datasets",
    response_model=dict,
    summary="List uploaded datasets (paginated)",
)
async def list_datasets(
    db: DbSession,
    page: int = Query(1, ge=1, description="Page number (1-based)."),
    page_size: int = Query(20, ge=1, le=100, description="Items per page."),
):
    """Return a paginated list of datasets."""
    items, total = await dataset_service.list_datasets(db, page=page, page_size=page_size)
    total_pages = (total + page_size - 1) // page_size if page_size else 0
    return {
        "items": [DatasetListItem.model_validate(i).model_dump() for i in items],
        "pagination": PaginationMeta(
            page=page, page_size=page_size, total=total, total_pages=total_pages
        ).model_dump(),
    }


@router.get(
    "/datasets/{dataset_id}",
    response_model=DatasetOut,
    summary="Get dataset detail",
)
async def get_dataset(db: DbSession, dataset_id: int):
    """Return a single dataset by ID."""
    dataset = await dataset_service.get_dataset(db, dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return dataset


@router.get(
    "/datasets/{dataset_id}/preview",
    response_model=DatasetPreview,
    summary="Preview dataset contents",
)
async def preview_dataset(
    db: DbSession,
    dataset_id: int,
    limit: int = Query(20, ge=1, le=100, description="Number of sample rows to return."),
):
    """Return column info and sample rows for a dataset."""
    preview = await dataset_service.preview_dataset(db, dataset_id, limit=limit)
    if not preview:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return preview


@router.get(
    "/datasets/{dataset_id}/inspect",
    response_model=DatasetInspection,
    summary="Inspect dataset columns and label statistics",
)
async def inspect_dataset(
    db: DbSession,
    dataset_id: int,
):
    """Categorise columns (timestamp / numeric sensor / label) and report
    normal vs attack record counts if labels exist."""
    inspection = await dataset_service.inspect_dataset(db, dataset_id)
    if not inspection:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return inspection


@router.delete(
    "/datasets/{dataset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a dataset",
)
async def delete_dataset(db: DbSession, dataset_id: int):
    """Delete a dataset and its stored file."""
    deleted = await dataset_service.delete_dataset(db, dataset_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return None
