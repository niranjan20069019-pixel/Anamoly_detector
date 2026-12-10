"""Statistical baseline anomaly detection methods.

Implements:
- Rolling Z-score: distance from rolling mean in units of rolling std.
- Median Absolute Deviation (MAD): robust distance from median.
- Interquartile Range (IQR): distance outside the [Q1 - k*IQR, Q3 + k*IQR] band.

These are fast, interpretable baselines that do not model temporal order.
They serve as sanity checks for the LSTM Autoencoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class StatisticalResult:
    """Result from a statistical baseline detector."""

    scores: np.ndarray  # anomaly score per observation
    flags: np.ndarray  # boolean anomaly flags per observation
    threshold: float  # threshold used for flagging
    method: str  # method name
    details: dict  # additional diagnostic information


def rolling_zscore(
    series: pd.Series,
    window: int = 30,
    threshold: float = 3.0,
) -> StatisticalResult:
    """Rolling Z-score anomaly detection.

    For each point, compute z = (x - rolling_mean) / rolling_std.
    Flag as anomaly if |z| > threshold.

    The first (window - 1) points have no rolling statistics and are
    assigned a score of 0.0 and flagged as False.

    Args:
        series: 1D pandas Series of numeric values.
        window: Rolling window size.
        threshold: Z-score threshold for flagging.

    Returns:
        StatisticalResult with scores and flags.
    """
    values = series.values.astype(np.float64)
    n = len(values)
    scores = np.zeros(n, dtype=np.float64)
    flags = np.zeros(n, dtype=bool)

    if n < window:
        return StatisticalResult(
            scores=scores,
            flags=flags,
            threshold=threshold,
            method="rolling_zscore",
            details={"window": window, "n_points": n},
        )

    rolling_mean = series.rolling(window=window, min_periods=window).mean().values
    rolling_std = series.rolling(window=window, min_periods=window).std().values

    valid = ~np.isnan(rolling_mean) & ~np.isnan(rolling_std) & (rolling_std > 0)
    scores[valid] = np.abs((values[valid] - rolling_mean[valid]) / rolling_std[valid])
    flags[valid] = scores[valid] > threshold

    return StatisticalResult(
        scores=scores,
        flags=flags,
        threshold=threshold,
        method="rolling_zscore",
        details={"window": window, "n_points": n, "n_anomalies": int(flags.sum())},
    )


def median_absolute_deviation(
    series: pd.Series,
    threshold: float = 3.0,
) -> StatisticalResult:
    """Median Absolute Deviation (MAD) anomaly detection.

    Uses the robust z-score: modified_z = 0.6745 * (x - median) / MAD,
    where MAD = median(|x - median|). Flag if |modified_z| > threshold.

    Args:
        series: 1D pandas Series of numeric values.
        threshold: Modified z-score threshold for flagging.

    Returns:
        StatisticalResult with scores and flags.
    """
    values = series.values.astype(np.float64)
    n = len(values)
    scores = np.zeros(n, dtype=np.float64)
    flags = np.zeros(n, dtype=bool)

    if n == 0:
        return StatisticalResult(
            scores=scores,
            flags=flags,
            threshold=threshold,
            method="mad",
            details={"n_points": n},
        )

    median = np.median(values)
    abs_deviation = np.abs(values - median)
    mad = np.median(abs_deviation)

    if mad > 0:
        scores = 0.6745 * abs_deviation / mad
        flags = scores > threshold
    else:
        # All values identical: no anomalies
        scores = np.zeros(n, dtype=np.float64)
        flags = np.zeros(n, dtype=bool)

    return StatisticalResult(
        scores=scores,
        flags=flags,
        threshold=threshold,
        method="mad",
        details={
            "median": float(median),
            "mad": float(mad),
            "n_points": n,
            "n_anomalies": int(flags.sum()),
        },
    )


def interquartile_range(
    series: pd.Series,
    k: float = 1.5,
) -> StatisticalResult:
    """Interquartile Range (IQR) anomaly detection.

    Flag values outside [Q1 - k * IQR, Q3 + k * IQR], where
    IQR = Q3 - Q1.

    The anomaly score is the normalized distance outside the band:
    - If x < Q1 - k*IQR: score = (Q1 - k*IQR - x) / IQR
    - If x > Q3 + k*IQR: score = (x - (Q3 + k*IQR)) / IQR
    - Otherwise: score = 0.0

    Args:
        series: 1D pandas Series of numeric values.
        k: IQR multiplier for the band (default 1.5).

    Returns:
        StatisticalResult with scores and flags.
    """
    values = series.values.astype(np.float64)
    n = len(values)
    scores = np.zeros(n, dtype=np.float64)
    flags = np.zeros(n, dtype=bool)

    if n == 0:
        return StatisticalResult(
            scores=scores,
            flags=flags,
            threshold=k,
            method="iqr",
            details={"n_points": n},
        )

    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1

    lower_bound = q1 - k * iqr
    upper_bound = q3 + k * iqr

    below = values < lower_bound
    above = values > upper_bound

    if iqr > 0:
        scores[below] = (lower_bound - values[below]) / iqr
        scores[above] = (values[above] - upper_bound) / iqr
    else:
        # IQR = 0 means all values in middle 50% are identical
        scores[below] = 1.0
        scores[above] = 1.0

    flags = below | above

    return StatisticalResult(
        scores=scores,
        flags=flags,
        threshold=k,
        method="iqr",
        details={
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
            "n_points": n,
            "n_anomalies": int(flags.sum()),
        },
    )


def detect_multivariate(
    df: pd.DataFrame,
    feature_columns: list[str],
    method: str = "rolling_zscore",
    **kwargs,
) -> dict[str, StatisticalResult]:
    """Run a statistical baseline on each feature column independently.

    Args:
        df: DataFrame with timestamp-sorted data.
        feature_columns: List of numeric feature column names.
        method: One of "rolling_zscore", "mad", "iqr".
        **kwargs: Additional keyword arguments for the specific method.

    Returns:
        Dict mapping feature column name to StatisticalResult.
    """
    methods = {
        "rolling_zscore": rolling_zscore,
        "mad": median_absolute_deviation,
        "iqr": interquartile_range,
    }

    if method not in methods:
        raise ValueError(
            f"Unknown method '{method}'. Choose from: {list(methods.keys())}"
        )

    results = {}
    for col in feature_columns:
        results[col] = methods[method](df[col], **kwargs)

    return results
