"""Data preprocessing for time-series anomaly detection.

Responsibilities:
- Handle missing values using a documented policy.
- Chronological train/validation/test split (no shuffling).
- Fit StandardScaler on training data only; reuse at inference.
- Save/load scaler for consistent preprocessing across training and inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class PreprocessingConfig:
    """Configuration for preprocessing pipeline."""

    small_gap_threshold: int = 5  # max consecutive missing values to interpolate
    train_ratio: float = 0.6
    val_ratio: float = 0.2
    test_ratio: float = 0.2
    random_state: int = 42


@dataclass
class SplitResult:
    """Result of chronological train/val/test split."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    scaler: StandardScaler
    feature_columns: list[str]
    train_indices: slice
    val_indices: slice
    test_indices: slice


@dataclass
class PreprocessingResult:
    """Full preprocessing result including scaled arrays."""

    train_scaled: np.ndarray
    val_scaled: np.ndarray
    test_scaled: np.ndarray
    scaler: StandardScaler
    feature_columns: list[str]
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    config: PreprocessingConfig


def handle_missing_values(
    df: pd.DataFrame,
    feature_columns: list[str],
    config: PreprocessingConfig,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Handle missing values with a documented policy.

    Policy:
    - Small gaps (<= small_gap_threshold consecutive NaNs): linear interpolation.
    - Larger gaps: forward fill, then backward fill for leading NaNs.
    - If a column is entirely NaN: raise ValueError.

    Args:
        df: Input DataFrame (already sorted by timestamp).
        feature_columns: Numeric feature column names.
        config: Preprocessing configuration.

    Returns:
        Tuple of (cleaned DataFrame, missing value counts per column before filling).
    """
    df = df.copy()
    missing_before: dict[str, int] = {}

    for col in feature_columns:
        missing_before[col] = int(df[col].isna().sum())

        if missing_before[col] == 0:
            continue

        if missing_before[col] == len(df):
            raise ValueError(
                f"Column '{col}' is entirely missing. Cannot preprocess."
            )

        # Identify consecutive NaN groups
        is_na = df[col].isna()
        na_groups = (is_na != is_na.shift()).cumsum()
        group_sizes = df.loc[is_na, col].groupby(na_groups[is_na]).size()

        small_gap_groups = group_sizes[group_sizes <= config.small_gap_threshold].index
        large_gap_groups = group_sizes[group_sizes > config.small_gap_threshold].index

        # Interpolate small gaps
        if len(small_gap_groups) > 0:
            small_mask = is_na & na_groups.isin(small_gap_groups)
            df.loc[small_mask, col] = df.loc[small_mask, col].interpolate(method="linear")

        # Forward fill then backward fill for remaining (large gaps)
        remaining_na = df[col].isna()
        if remaining_na.any():
            df[col] = df[col].ffill().bfill()

    return df, missing_before


def chronological_split(
    df: pd.DataFrame,
    config: PreprocessingConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, slice, slice, slice]:
    """Split data chronologically into train/validation/test.

    No shuffling is performed to avoid leaking future information into training.

    Args:
        df: Input DataFrame sorted by timestamp ascending.
        config: Preprocessing configuration.

    Returns:
        Tuple of (train_df, val_df, test_df, train_slice, val_slice, test_slice).
    """
    total_ratio = config.train_ratio + config.val_ratio + config.test_ratio
    if not np.isclose(total_ratio, 1.0):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total_ratio}"
        )

    n = len(df)
    train_end = int(n * config.train_ratio)
    val_end = int(n * (config.train_ratio + config.val_ratio))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    train_slice = slice(0, train_end)
    val_slice = slice(train_end, val_end)
    test_slice = slice(val_end, n)

    return train_df, val_df, test_df, train_slice, val_slice, test_slice


def fit_scaler(
    train_df: pd.DataFrame,
    feature_columns: list[str],
) -> StandardScaler:
    """Fit StandardScaler on training features only.

    NEVER fit on validation or test data to avoid data leakage.

    Args:
        train_df: Training DataFrame.
        feature_columns: Numeric feature column names.

    Returns:
        Fitted StandardScaler.
    """
    scaler = StandardScaler()
    scaler.fit(train_df[feature_columns].values)
    return scaler


def transform_with_scaler(
    scaler: StandardScaler,
    df: pd.DataFrame,
    feature_columns: list[str],
) -> np.ndarray:
    """Transform data using a previously fitted scaler.

    Args:
        scaler: Fitted StandardScaler.
        df: DataFrame to transform.
        feature_columns: Numeric feature column names.

    Returns:
        Scaled numpy array.
    """
    return scaler.transform(df[feature_columns].values)


def save_scaler(scaler: StandardScaler, path: str) -> None:
    """Save scaler to disk using joblib."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path: str) -> StandardScaler:
    """Load scaler from disk using joblib."""
    return joblib.load(path)


def preprocess_pipeline(
    df: pd.DataFrame,
    feature_columns: list[str],
    config: Optional[PreprocessingConfig] = None,
) -> PreprocessingResult:
    """Run the full preprocessing pipeline.

    Steps:
    1. Handle missing values.
    2. Chronological train/val/test split.
    3. Fit StandardScaler on training data only.
    4. Transform train, val, and test with the fitted scaler.

    Args:
        df: Input DataFrame sorted by timestamp ascending.
        feature_columns: Numeric feature column names.
        config: Preprocessing configuration (uses defaults if None).

    Returns:
        PreprocessingResult with scaled arrays and metadata.
    """
    if config is None:
        config = PreprocessingConfig()

    # Handle missing values
    df_clean, _ = handle_missing_values(df, feature_columns, config)

    # Chronological split
    train_df, val_df, test_df, train_slice, val_slice, test_slice = chronological_split(
        df_clean, config
    )

    # Fit scaler on training data only
    scaler = fit_scaler(train_df, feature_columns)

    # Transform all splits
    train_scaled = transform_with_scaler(scaler, train_df, feature_columns)
    val_scaled = transform_with_scaler(scaler, val_df, feature_columns)
    test_scaled = transform_with_scaler(scaler, test_df, feature_columns)

    return PreprocessingResult(
        train_scaled=train_scaled,
        val_scaled=val_scaled,
        test_scaled=test_scaled,
        scaler=scaler,
        feature_columns=feature_columns,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        config=config,
    )
