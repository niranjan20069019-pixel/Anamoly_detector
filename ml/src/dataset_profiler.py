"""Dataset Profiling Engine.

Analyses an uploaded time-series dataset and extracts characteristics needed
for the Intelligent Auto Model Selector.  All expensive statistical tests
(e.g. ADF stationarity, autocorrelation) are skipped for large datasets to
keep profiling fast.

Outputs a DatasetProfile dataclass that the ModelSelector consumes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

# Threshold: datasets larger than this skip expensive stats
_LARGE_DATASET_ROWS = 50_000
# Subsample size for expensive tests on large data
_SUBSAMPLE_ROWS = 5_000


@dataclass
class DatasetProfile:
    """Full profile of a time-series dataset."""

    # --- Size ---
    n_rows: int = 0
    n_columns: int = 0
    n_numeric_features: int = 0
    n_categorical_features: int = 0

    # --- Temporal ---
    has_timestamp: bool = False
    sampling_freq_seconds: Optional[float] = None  # median inter-sample gap in seconds
    sampling_irregular: bool = False               # std > 20 % of median gap

    # --- Data quality ---
    missing_value_pct: float = 0.0   # across all feature columns
    duplicate_row_pct: float = 0.0
    duplicate_timestamp_pct: float = 0.0

    # --- Univariate / multivariate ---
    is_univariate: bool = True

    # --- Statistical characteristics (computed on subsample for large data) ---
    has_seasonality: bool = False
    has_trend: bool = False
    is_stationary: bool = True       # rough heuristic, not full ADF
    autocorrelation_strength: float = 0.0  # mean lag-1 autocorr across features
    noise_level: float = 0.0        # mean coefficient of variation across features
    has_extreme_outliers: bool = False  # any feature has |z| > 6 anywhere

    # --- Computational cost estimate ---
    estimated_cost: str = "low"   # low | medium | high

    # --- Profiling timing ---
    profiling_seconds: float = 0.0

    # --- Extra info for transparency ---
    label_col: Optional[str] = None
    feature_columns: list = field(default_factory=list)
    dataset_size_mb: float = 0.0
    large_dataset: bool = False


def profile_dataset(
    df: pd.DataFrame,
    feature_columns: list[str],
    timestamp_column: Optional[str] = "timestamp",
    dataset_size_bytes: int = 0,
) -> DatasetProfile:
    """Profile a time-series DataFrame.

    Fast path for large datasets: expensive statistical tests are either
    skipped or run on a random subsample.

    Args:
        df: Cleaned DataFrame (after validation, before preprocessing).
        feature_columns: Numeric sensor column names.
        timestamp_column: Name of the timestamp column (may be None).
        dataset_size_bytes: Original file size in bytes (for cost estimation).

    Returns:
        DatasetProfile with all extracted characteristics.
    """
    t0 = time.perf_counter()

    n_rows = len(df)
    n_columns = len(df.columns)
    large = n_rows > _LARGE_DATASET_ROWS
    size_mb = dataset_size_bytes / (1024 * 1024) if dataset_size_bytes else 0.0

    # --- Feature counts ---
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    if timestamp_column in cat_cols:
        cat_cols.remove(timestamp_column)
    if timestamp_column in numeric_cols:
        numeric_cols.remove(timestamp_column)

    n_numeric = len(feature_columns)
    n_cat = len([c for c in cat_cols if c not in (timestamp_column,)])

    # --- Timestamp / sampling ---
    has_ts = timestamp_column is not None and timestamp_column in df.columns
    sampling_freq_sec = None
    sampling_irregular = False

    if has_ts:
        try:
            ts = pd.to_datetime(df[timestamp_column], errors="coerce").dropna()
            if len(ts) >= 2:
                diffs = ts.sort_values().diff().dropna().dt.total_seconds()
                if len(diffs) > 0:
                    median_gap = float(diffs.median())
                    std_gap = float(diffs.std())
                    sampling_freq_sec = median_gap if median_gap > 0 else None
                    if median_gap > 0:
                        sampling_irregular = (std_gap / median_gap) > 0.20
        except Exception:
            pass

    # --- Missing values ---
    missing_pct = 0.0
    if feature_columns:
        total_cells = n_rows * len(feature_columns)
        missing_cells = df[feature_columns].isna().sum().sum()
        missing_pct = float(missing_cells / total_cells * 100) if total_cells > 0 else 0.0

    # --- Duplicate rows / timestamps ---
    dup_row_pct = 0.0
    dup_ts_pct = 0.0
    if n_rows > 0:
        dup_row_pct = float(df.duplicated().sum() / n_rows * 100)
        if has_ts and timestamp_column in df.columns:
            dup_ts_pct = float(df[timestamp_column].duplicated().sum() / n_rows * 100)

    # --- Univariate vs multivariate ---
    is_univariate = len(feature_columns) == 1

    # --- Subsample for heavy stats ---
    feat_df = df[feature_columns].copy()
    if large and len(feat_df) > _SUBSAMPLE_ROWS:
        feat_sample = feat_df.sample(n=_SUBSAMPLE_ROWS, random_state=42)
    else:
        feat_sample = feat_df

    feat_arr = feat_sample.dropna().values.astype(np.float64)

    # --- Extreme outliers (vectorised z-score) ---
    has_extreme_outliers = False
    autocorr_strength = 0.0
    noise_level = 0.0
    is_stationary = True
    has_trend = False
    has_seasonality = False

    if feat_arr.shape[0] >= 10 and feat_arr.shape[1] > 0:
        col_means = feat_arr.mean(axis=0)
        col_stds = feat_arr.std(axis=0)
        col_stds_safe = np.where(col_stds == 0, 1.0, col_stds)
        z_scores = np.abs((feat_arr - col_means) / col_stds_safe)
        has_extreme_outliers = bool((z_scores > 6).any())

        # --- Noise level: mean coefficient of variation ---
        cv_values = []
        for i in range(feat_arr.shape[1]):
            col = feat_arr[:, i]
            m = abs(col.mean())
            s = col.std()
            if m > 1e-10:
                cv_values.append(s / m)
        noise_level = float(np.mean(cv_values)) if cv_values else 0.0

        # --- Autocorrelation (lag-1) ---
        autocorrs = []
        for i in range(min(feat_arr.shape[1], 20)):  # cap at 20 features
            col = feat_arr[:, i]
            if len(col) > 1 and col.std() > 1e-10:
                try:
                    ac = float(pd.Series(col).autocorr(lag=1))
                    if not np.isnan(ac):
                        autocorrs.append(abs(ac))
                except Exception:
                    pass
        autocorr_strength = float(np.mean(autocorrs)) if autocorrs else 0.0

        # --- Trend heuristic (linear regression slope significance) ---
        # Only computed if dataset is small enough
        if not large and feat_arr.shape[0] >= 20:
            slopes = []
            x = np.arange(feat_arr.shape[0], dtype=np.float64)
            x_centered = x - x.mean()
            denom = (x_centered ** 2).sum()
            if denom > 0:
                for i in range(min(feat_arr.shape[1], 10)):
                    col = feat_arr[:, i]
                    slope = (x_centered * (col - col.mean())).sum() / denom
                    # Normalised slope: slope * n / range
                    col_range = col.max() - col.min()
                    if col_range > 1e-10:
                        norm_slope = abs(slope) * feat_arr.shape[0] / col_range
                        slopes.append(norm_slope)
            has_trend = bool(np.mean(slopes) > 0.1) if slopes else False
        elif large:
            # Quick trend check on first feature via beginning vs end mean
            col0 = feat_arr[:, 0]
            first_q = col0[:len(col0) // 4]
            last_q = col0[3 * len(col0) // 4:]
            if first_q.std() > 1e-10 and last_q.std() > 1e-10:
                relative_change = abs(last_q.mean() - first_q.mean()) / (abs(first_q.mean()) + 1e-10)
                has_trend = bool(relative_change > 0.15)

        # --- Stationarity heuristic (variance stability) ---
        # Rough check: std of first half vs std of second half
        if feat_arr.shape[0] >= 20:
            mid = feat_arr.shape[0] // 2
            std1 = feat_arr[:mid].std()
            std2 = feat_arr[mid:].std()
            is_stationary = bool(abs(std1 - std2) / (max(std1, std2) + 1e-10) < 0.5)

        # --- Seasonality: periodicity in autocorrelation ---
        # Very lightweight: check if autocorr at lag 2-10 is higher than lag 1
        if autocorr_strength > 0.3 and feat_arr.shape[0] >= 30 and not large:
            lag2_autocorrs = []
            for i in range(min(feat_arr.shape[1], 5)):
                col = feat_arr[:, i]
                if col.std() > 1e-10:
                    try:
                        for lag in [2, 5, 10]:
                            ac = float(pd.Series(col).autocorr(lag=lag))
                            if not np.isnan(ac):
                                lag2_autocorrs.append(abs(ac))
                    except Exception:
                        pass
            if lag2_autocorrs:
                has_seasonality = bool(max(lag2_autocorrs) > autocorr_strength * 0.9)

    # --- Computational cost estimate ---
    if n_rows > 100_000 or n_numeric > 30:
        estimated_cost = "high"
    elif n_rows > 10_000 or n_numeric > 10:
        estimated_cost = "medium"
    else:
        estimated_cost = "low"

    profiling_time = time.perf_counter() - t0

    return DatasetProfile(
        n_rows=n_rows,
        n_columns=n_columns,
        n_numeric_features=n_numeric,
        n_categorical_features=n_cat,
        has_timestamp=has_ts,
        sampling_freq_seconds=sampling_freq_sec,
        sampling_irregular=sampling_irregular,
        missing_value_pct=missing_pct,
        duplicate_row_pct=dup_row_pct,
        duplicate_timestamp_pct=dup_ts_pct,
        is_univariate=is_univariate,
        has_seasonality=has_seasonality,
        has_trend=has_trend,
        is_stationary=is_stationary,
        autocorrelation_strength=autocorr_strength,
        noise_level=noise_level,
        has_extreme_outliers=has_extreme_outliers,
        estimated_cost=estimated_cost,
        profiling_seconds=profiling_time,
        feature_columns=list(feature_columns),
        dataset_size_mb=size_mb,
        large_dataset=large,
    )
