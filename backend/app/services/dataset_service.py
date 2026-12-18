"""Dataset service: upload, validation, CRUD, and preview.

Business logic for dataset management, delegated to by API route handlers.
File validation and CSV parsing use ml.src.data_loader.
"""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Optional

import pandas as pd
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import Dataset
from app.schemas.dataset import (
    DatasetColumnInfo,
    DatasetCreate,
    DatasetInspection,
    DatasetListItem,
    DatasetOut,
    DatasetPreview,
    UploadValidationError,
)
from ml.src.data_loader import load_csv

# Chunk size for streaming upload to disk (1 MiB)
_STREAM_CHUNK = 1 * 1024 * 1024


def _safe_filename(filename: str) -> str:
    """Generate a safe server-side filename to prevent path traversal."""
    base = os.path.basename(filename)
    base = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
    stem, ext = os.path.splitext(base)
    return f"{stem}_{uuid.uuid4().hex[:8]}{ext}"


class DatasetService:
    async def create_dataset(
        self,
        db: AsyncSession,
        upload_file,
        timestamp_column: str = "timestamp",
        feature_columns: Optional[list[str]] = None,
        upload_dir: str = "backend/uploads",
        max_upload_mb: int = 50,
    ) -> DatasetOut:
        """Stream upload to disk, validate, and register the dataset.

        Streams in 1 MiB chunks to avoid loading the entire file into memory
        before writing. Validates file extension and CSV structure before
        persisting.
        """
        os.makedirs(upload_dir, exist_ok=True)

        # Must be a CSV (extension check before reading anything)
        if not upload_file.filename or not upload_file.filename.lower().endswith(".csv"):
            raise ValueError("Only CSV files are accepted.")

        max_bytes = max_upload_mb * 1024 * 1024
        safe_name = _safe_filename(upload_file.filename)
        stored_path = os.path.abspath(os.path.join(upload_dir, safe_name))

        # Stream to disk in chunks; check for LFS pointer and size limit early.
        total_bytes = 0
        lfs_checked = False
        comma_found = False
        try:
            with open(stored_path, "wb") as out_f:
                while True:
                    chunk = await upload_file.read(_STREAM_CHUNK)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        out_f.close()
                        try:
                            os.remove(stored_path)
                        except OSError:
                            pass
                        raise ValueError(
                            f"File too large: > {max_upload_mb} MB limit."
                        )
                    # LFS pointer check on first chunk
                    if not lfs_checked:
                        lfs_checked = True
                        header = chunk[:100].decode("utf-8", errors="replace")
                        if header.startswith("version https://git-lfs.github.com/spec/"):
                            out_f.close()
                            try:
                                os.remove(stored_path)
                            except OSError:
                                pass
                            raise ValueError(
                                "This file is a Git LFS pointer, not a real CSV. "
                                "Run 'git lfs pull' in the dataset repository to fetch the real file."
                            )
                    # CSV structure check: must have commas in the first 4 KiB
                    if not comma_found and total_bytes <= 4096:
                        if b"," in chunk[:4096]:
                            comma_found = True
                    out_f.write(chunk)
        except ValueError:
            raise
        except Exception as exc:
            try:
                os.remove(stored_path)
            except OSError:
                pass
            raise ValueError(f"Failed to save uploaded file: {exc}") from exc

        if not comma_found and total_bytes <= 4096:
            # Only 4 KiB or less uploaded and no comma found
            try:
                os.remove(stored_path)
            except OSError:
                pass
            raise ValueError(
                "File does not appear to be a valid CSV (no comma-separated values "
                "found in the first 4 KB)."
            )

        # Validate CSV via ml.data_loader (reads from disk — no second memory copy)
        result = load_csv(
            path=stored_path,
            timestamp_column=timestamp_column,
            feature_columns=feature_columns,
        )
        if not result.is_valid:
            try:
                os.remove(stored_path)
            except OSError:
                pass
            raise ValueError("; ".join(result.error_messages))

        dataset = Dataset(
            filename=upload_file.filename,
            stored_path=stored_path,
            row_count=result.row_count,
            timestamp_column=result.timestamp_column,
            feature_columns=result.feature_columns,
        )
        db.add(dataset)
        await db.flush()
        await db.refresh(dataset)

        return DatasetOut.model_validate(dataset)

    async def list_datasets(
        self, db: AsyncSession, page: int = 1, page_size: int = 20
    ) -> tuple[list[DatasetListItem], int]:
        """Paginated list of datasets, newest first."""
        count_q = select(func.count(Dataset.id))
        total = (await db.execute(count_q)).scalar_one()

        q = (
            select(Dataset)
            .order_by(Dataset.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = (await db.execute(q)).scalars().all()

        items = [
            DatasetListItem(
                id=r.id,
                filename=r.filename,
                row_count=r.row_count,
                timestamp_column=r.timestamp_column,
                feature_columns=r.feature_columns,
                created_at=r.created_at.isoformat(),
            )
            for r in rows
        ]
        return items, total

    async def get_dataset(self, db: AsyncSession, dataset_id: int) -> Optional[DatasetOut]:
        """Return a single dataset by ID."""
        dataset = await db.get(Dataset, dataset_id)
        if not dataset:
            return None
        return DatasetOut.model_validate(dataset)

    async def preview_dataset(
        self, db: AsyncSession, dataset_id: int, limit: int = 20
    ) -> Optional[DatasetPreview]:
        """Return column info and sample rows for preview."""
        dataset = await db.get(Dataset, dataset_id)
        if not dataset:
            return None

        result = load_csv(
            path=dataset.stored_path,
            timestamp_column=dataset.timestamp_column,
            feature_columns=dataset.feature_columns,
        )
        if not result.is_valid:
            return None

        df = result.dataframe
        sample = df.head(limit)

        columns = []
        for col in df.columns:
            is_numeric = col in result.feature_columns or col == dataset.timestamp_column
            columns.append(
                DatasetColumnInfo(
                    name=col,
                    dtype=str(result.column_info.get(col, "")),
                    missing_count=int(result.missing_value_counts.get(col, 0)),
                    is_numeric=bool(pd.api.types.is_numeric_dtype(df[col])),
                )
            )

        return DatasetPreview(
            columns=columns,
            row_count=result.row_count,
            sample_rows=sample.to_dict(orient="records"),
            timestamp_column=result.timestamp_column,
            feature_columns=result.feature_columns,
        )

    async def inspect_dataset(
        self, db: AsyncSession, dataset_id: int
    ) -> Optional[DatasetInspection]:
        """Categorise columns and report label statistics for a dataset."""
        dataset = await db.get(Dataset, dataset_id)
        if not dataset:
            return None

        result = load_csv(
            path=dataset.stored_path,
            timestamp_column=dataset.timestamp_column,
            feature_columns=dataset.feature_columns,
        )
        if not result.is_valid:
            return None

        df = result.dataframe

        # Identify candidate timestamp columns (datetime-like or parseable).
        timestamp_columns: list[str] = []
        for col in df.columns:
            if col == dataset.timestamp_column:
                timestamp_columns.append(col)
                continue
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().mean() > 0.8:
                    timestamp_columns.append(col)
            except Exception:
                continue

        # Numeric sensor columns = numeric columns excluding timestamp & label.
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        label_candidates = [
            c for c in df.columns
            if c not in numeric_cols and c not in timestamp_columns
        ]
        # Also treat numeric columns that look like labels (values within {0,1},
        # including a single-class all-zero label column) as label candidates.
        _label_alias_names = {"is_anomaly", "anomaly", "attack", "label", "target"}
        for c in list(numeric_cols):
            vals = df[c].dropna().unique()
            looks_binary = len(vals) <= 2 and set(vals.tolist()).issubset({0, 1})
            is_alias_named = c.lower() in _label_alias_names
            if looks_binary and (len(vals) == 2 or is_alias_named):
                label_candidates.append(c)
        # De-duplicate preserving order.
        seen = set()
        label_candidates = [c for c in label_candidates if not (c in seen or seen.add(c))]

        sensor_columns = [c for c in numeric_cols if c not in label_candidates]

        # Label statistics.
        normal_count: Optional[int] = None
        attack_count: Optional[int] = None
        actual_label = None
        for c in label_candidates:
            if c in df.columns:
                actual_label = c
                break
        if actual_label:
            try:
                lab = df[actual_label].dropna()
                normal_count = int((lab == 0).sum())
                attack_count = int((lab != 0).sum())
            except Exception:
                pass

        columns = []
        for col in df.columns:
            columns.append(
                DatasetColumnInfo(
                    name=col,
                    dtype=str(result.column_info.get(col, "")),
                    missing_count=int(result.missing_value_counts.get(col, 0)),
                    is_numeric=bool(pd.api.types.is_numeric_dtype(df[col])),
                )
            )

        return DatasetInspection(
            dataset_id=dataset_id,
            timestamp_column=dataset.timestamp_column,
            timestamp_columns=timestamp_columns,
            numeric_sensor_columns=sensor_columns,
            label_columns=label_candidates,
            normal_count=normal_count,
            attack_count=attack_count,
            row_count=result.row_count,
            columns=columns,
        )

    async def delete_dataset(self, db: AsyncSession, dataset_id: int) -> bool:
        """Delete a dataset record and its stored file."""
        dataset = await db.get(Dataset, dataset_id)
        if not dataset:
            return False
        try:
            if os.path.exists(dataset.stored_path):
                os.remove(dataset.stored_path)
        except OSError:
            pass
        await db.delete(dataset)
        await db.flush()
        return True


dataset_service = DatasetService()
