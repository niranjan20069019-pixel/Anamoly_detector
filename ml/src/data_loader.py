"""Data loading and validation for time-series CSV datasets.

Responsibilities:
- Load CSV file into a pandas DataFrame.
- Parse and validate the timestamp column.
- Detect and report duplicate timestamps.
- Validate that required numeric feature columns exist.
- Return a clean DataFrame with a sorted DatetimeIndex.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class LoadResult:
    """Result of loading and validating a CSV dataset."""

    dataframe: pd.DataFrame
    timestamp_column: str
    feature_columns: list[str]
    label_column: Optional[str]
    row_count: int
    column_info: dict[str, str]
    missing_value_counts: dict[str, int]
    duplicate_timestamps: int
    invalid_timestamps: int
    is_valid: bool
    error_messages: list[str]
    # Data-quality repair metadata (rows removed during cleaning).
    dropped_invalid_timestamp_rows: int = 0
    deduplicated_timestamp_rows: int = 0
    constant_columns: Optional[list[str]] = None


def load_csv(
    path: str,
    timestamp_column: str = "timestamp",
    feature_columns: Optional[list[str]] = None,
    label_column: Optional[str] = None,
) -> LoadResult:
    """Load and validate a time-series CSV file.

    Args:
        path: Path to the CSV file.
        timestamp_column: Name of the timestamp column.
        feature_columns: List of numeric feature column names. If None,
            all numeric columns (except timestamp and label) are used.
        label_column: Optional name of the ground-truth label column.

    Returns:
        LoadResult containing the validated DataFrame and metadata.
    """
    error_messages: list[str] = []

    # --- Read CSV ---
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        error_messages.append(f"File not found: {path}")
        return _empty_result(error_messages)
    except pd.errors.EmptyDataError:
        error_messages.append("CSV file is empty.")
        return _empty_result(error_messages)
    except pd.errors.ParserError as exc:
        error_messages.append(f"Failed to parse CSV: {exc}")
        return _empty_result(error_messages)

    if df.empty:
        error_messages.append("CSV file contains no data rows.")
        return _empty_result(error_messages)

    # --- Validate / auto-detect timestamp column exists ---
    _TIMESTAMP_ALIASES = ("timestamp", "Timestamp", "time", "Time", "date", "Date", "datetime", "Datetime")
    resolved_timestamp = timestamp_column
    if resolved_timestamp not in df.columns:
        for alias in _TIMESTAMP_ALIASES:
            if alias in df.columns:
                resolved_timestamp = alias
                break
        else:
            error_messages.append(
                f"Timestamp column '{timestamp_column}' not found. "
                f"Available columns: {list(df.columns)}"
            )
            return _build_result(df, timestamp_column, feature_columns, label_column, error_messages)

    # --- Auto-detect label column when not provided ---
    # A ground-truth label column is recognized by name alias when its values
    # are all in {0, 1}. A single-class label column (all zeros) still counts:
    # it must be reported as "no attack rows labelled" rather than silently
    # treated as a constant sensor.
    _LABEL_ALIASES = {"is_anomaly", "anomaly", "attack", "label", "target"}
    resolved_label = label_column
    if resolved_label is None or resolved_label not in df.columns:
        for col in df.columns:
            if col.lower() in _LABEL_ALIASES:
                try:
                    vals = df[col].dropna().unique()
                    if len(vals) <= 2 and set(vals.tolist()).issubset({0, 1}):
                        resolved_label = col
                        break
                except Exception:
                    continue

    # --- Parse timestamps ---
    invalid_timestamps = 0
    try:
        parsed = pd.to_datetime(df[resolved_timestamp], errors="coerce")
        invalid_timestamps = int(parsed.isna().sum())
        df[resolved_timestamp] = parsed
    except Exception as exc:  # pylint: disable=broad-except
        error_messages.append(f"Failed to parse timestamps: {exc}")
        return _build_result(df, resolved_timestamp, feature_columns, resolved_label, error_messages)

    # Drop rows with invalid/missing timestamps instead of rejecting the file.
    # The count is reported so the caller can surface data-quality issues.
    dropped_invalid_rows = 0
    if invalid_timestamps > 0:
        mask = df[resolved_timestamp].notna()
        dropped_invalid_rows = int((~mask).sum())
        df = df[mask].reset_index(drop=True)
        if df.empty:
            error_messages.append(
                "All rows have invalid timestamps; nothing left to analyse."
            )
            return _build_result(df, resolved_timestamp, feature_columns,
                                 resolved_label, error_messages)

    # --- Sort by timestamp ascending ---
    df = df.sort_values(by=resolved_timestamp).reset_index(drop=True)

    # --- Detect and resolve duplicate timestamps ---
    # Industrial feeds frequently contain duplicated samples. Keep the last
    # occurrence of each timestamp (most recent write) and report the count
    # instead of rejecting an otherwise usable dataset.
    duplicate_timestamps = int(df[resolved_timestamp].duplicated().sum())
    deduplicated_rows = 0
    if duplicate_timestamps > 0:
        keep_mask = ~df[resolved_timestamp].duplicated(keep="last")
        deduplicated_rows = int((~keep_mask).sum())
        df = df[keep_mask].reset_index(drop=True)

    # --- Determine feature columns ---
    available_numeric = df.select_dtypes(include="number").columns.tolist()
    if resolved_label and resolved_label in available_numeric:
        available_numeric.remove(resolved_label)

    # Constant sensor columns carry no anomaly signal and break MAD/std-based
    # statistics; detect and exclude them from the feature schema.
    constant_columns = [
        c for c in available_numeric
        if df[c].nunique(dropna=False) <= 1
    ]
    if constant_columns:
        available_numeric = [c for c in available_numeric if c not in constant_columns]

    if feature_columns is None:
        resolved_features = available_numeric
    else:
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            error_messages.append(
                f"Feature column(s) not found: {missing}. "
                f"Available: {list(df.columns)}"
            )
            resolved_features = [c for c in feature_columns if c in df.columns]
        else:
            resolved_features = feature_columns

    # Validate features are numeric
    non_numeric_features = [c for c in resolved_features if c not in available_numeric]
    if non_numeric_features:
        error_messages.append(
            f"Feature column(s) are not numeric: {non_numeric_features}"
        )
        resolved_features = [c for c in resolved_features if c in available_numeric]

    if not resolved_features:
        error_messages.append("No valid numeric feature columns available.")

    # --- Missing value counts ---
    missing_value_counts = {}
    for col in [resolved_timestamp] + resolved_features:
        if col in df.columns:
            missing_value_counts[col] = int(df[col].isna().sum())

    # --- Column type info ---
    column_info = {col: str(df[col].dtype) for col in df.columns}

    is_valid = len(error_messages) == 0

    return LoadResult(
        dataframe=df,
        timestamp_column=resolved_timestamp,
        feature_columns=resolved_features,
        label_column=resolved_label if resolved_label in df.columns else None,
        row_count=len(df),
        column_info=column_info,
        missing_value_counts=missing_value_counts,
        duplicate_timestamps=duplicate_timestamps,
        invalid_timestamps=invalid_timestamps,
        is_valid=is_valid,
        error_messages=error_messages,
        dropped_invalid_timestamp_rows=dropped_invalid_rows,
        deduplicated_timestamp_rows=deduplicated_rows,
        constant_columns=constant_columns,
    )


def _empty_result(error_messages: list[str]) -> LoadResult:
    return LoadResult(
        dataframe=pd.DataFrame(),
        timestamp_column="",
        feature_columns=[],
        label_column=None,
        row_count=0,
        column_info={},
        missing_value_counts={},
        duplicate_timestamps=0,
        invalid_timestamps=0,
        is_valid=False,
        error_messages=error_messages,
        dropped_invalid_timestamp_rows=0,
        deduplicated_timestamp_rows=0,
        constant_columns=[],
    )


def _build_result(
    df: pd.DataFrame,
    timestamp_column: str,
    feature_columns: Optional[list[str]],
    label_column: Optional[str],
    error_messages: list[str],
) -> LoadResult:
    """Build a LoadResult when early validation fails (before full processing)."""
    available_numeric = df.select_dtypes(include="number").columns.tolist()
    if label_column and label_column in available_numeric:
        available_numeric.remove(label_column)

    if feature_columns is None:
        resolved_features = available_numeric
    else:
        resolved_features = [c for c in feature_columns if c in df.columns]

    missing_value_counts = {}
    for col in df.columns:
        missing_value_counts[col] = int(df[col].isna().sum())

    return LoadResult(
        dataframe=df,
        timestamp_column=timestamp_column,
        feature_columns=resolved_features,
        label_column=label_column if label_column in df.columns else None,
        row_count=len(df),
        column_info={col: str(df[col].dtype) for col in df.columns},
        missing_value_counts=missing_value_counts,
        duplicate_timestamps=0,
        invalid_timestamps=0,
        is_valid=False,
        error_messages=error_messages,
        dropped_invalid_timestamp_rows=0,
        deduplicated_timestamp_rows=0,
        constant_columns=[],
    )
