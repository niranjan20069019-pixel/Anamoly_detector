"""Threshold calibration for anomaly detection.

Responsibilities:
- Compute anomaly threshold from normal validation reconstruction errors.
- Support percentile-based threshold (default: 99th percentile).
- Convert scores into normal/anomaly flags.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ThresholdResult:
    """Result of threshold calibration."""

    threshold: float
    method: str
    scores: np.ndarray
    flags: np.ndarray
    details: dict


def calibrate_threshold(
    normal_scores: np.ndarray,
    percentile: float = 99.0,
) -> tuple[float, str]:
    """Calibrate anomaly threshold from normal validation scores.

    Uses a high percentile of reconstruction errors on normal validation
    windows as the threshold. This is a starting point, not a universal
    optimum.

    Args:
        normal_scores: 1D array of reconstruction errors from normal windows.
        percentile: Percentile to use as threshold (default 99.0).

    Returns:
        Tuple of (threshold_value, method_description).
    """
    if len(normal_scores) == 0:
        return 0.0, "empty"

    threshold = float(np.percentile(normal_scores, percentile))
    method = f"percentile_{percentile}"

    return threshold, method


def apply_threshold(
    scores: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """Convert anomaly scores to boolean flags using a threshold.

    Args:
        scores: 1D array of anomaly scores.
        threshold: Threshold value.

    Returns:
        1D boolean array where True = anomaly.
    """
    return scores > threshold


def evaluate_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> dict:
    """Evaluate threshold performance against ground-truth labels.

    Args:
        scores: 1D array of anomaly scores.
        labels: 1D array of ground-truth labels (0=normal, 1=anomaly).
        threshold: Threshold value.

    Returns:
        Dict with precision, recall, F1, confusion matrix counts.
    """
    from ml.src.evaluate import compute_metrics

    flags = apply_threshold(scores, threshold)
    return compute_metrics(flags, labels)
