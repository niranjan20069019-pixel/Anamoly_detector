"""Evaluation metrics for anomaly detection.

Computes precision, recall, F1-score, confusion matrix, and related
statistics. Only computes label-based metrics when ground-truth labels
are available; otherwise returns detection statistics only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ConfusionMatrix:
    """Confusion matrix counts."""

    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int


@dataclass
class EvaluationResult:
    """Complete evaluation result."""

    precision: Optional[float]
    recall: Optional[float]
    f1_score: Optional[float]
    confusion_matrix: ConfusionMatrix
    support_anomalies: int  # total true anomalies in labels
    support_normal: int  # total true normal in labels
    n_predicted_anomalies: int
    n_predicted_normal: int
    false_alarms_per_day: Optional[float]
    inference_time_seconds: Optional[float]
    has_labels: bool


def compute_metrics(
    predictions: np.ndarray,
    labels: np.ndarray,
    n_days: Optional[float] = None,
    inference_time_seconds: Optional[float] = None,
) -> EvaluationResult:
    """Compute precision, recall, F1, and confusion matrix.

    Args:
        predictions: 1D boolean array (True = anomaly detected).
        labels: 1D array of ground truth (0 = normal, 1 = anomaly).
        n_days: Number of days in the dataset (for false alarms per day).
        inference_time_seconds: Total inference time.

    Returns:
        EvaluationResult with all metrics. If labels contain no anomalies
        or no normal points, precision/recall/F1 may be None.
    """
    predictions = np.asarray(predictions, dtype=bool)
    labels = np.asarray(labels, dtype=int)

    if len(predictions) != len(labels):
        raise ValueError(
            f"Length mismatch: predictions={len(predictions)}, labels={len(labels)}"
        )

    # Confusion matrix
    tp = int(np.sum((predictions == True) & (labels == 1)))
    fp = int(np.sum((predictions == True) & (labels == 0)))
    tn = int(np.sum((predictions == False) & (labels == 0)))
    fn = int(np.sum((predictions == False) & (labels == 1)))

    cm = ConfusionMatrix(
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
    )

    support_anomalies = int(np.sum(labels == 1))
    support_normal = int(np.sum(labels == 0))
    n_predicted_anomalies = int(np.sum(predictions))
    n_predicted_normal = int(np.sum(~predictions))

    # Precision, Recall, F1
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None

    if tp + fp > 0:
        precision = tp / (tp + fp)
    if tp + fn > 0:
        recall = tp / (tp + fn)
    if precision is not None and recall is not None:
        if precision + recall > 0:
            f1_score = 2 * precision * recall / (precision + recall)

    # False alarms per day
    false_alarms_per_day: Optional[float] = None
    if n_days is not None and n_days > 0:
        false_alarms_per_day = fp / n_days

    has_labels = support_anomalies > 0 and support_normal > 0

    return EvaluationResult(
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        confusion_matrix=cm,
        support_anomalies=support_anomalies,
        support_normal=support_normal,
        n_predicted_anomalies=n_predicted_anomalies,
        n_predicted_normal=n_predicted_normal,
        false_alarms_per_day=false_alarms_per_day,
        inference_time_seconds=inference_time_seconds,
        has_labels=has_labels,
    )


def compute_metrics_from_scores(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    n_days: Optional[float] = None,
    inference_time_seconds: Optional[float] = None,
) -> EvaluationResult:
    """Compute metrics from raw anomaly scores and a threshold.

    Args:
        scores: 1D array of anomaly scores.
        labels: 1D array of ground-truth labels (0/1).
        threshold: Threshold for flagging anomalies.
        n_days: Number of days in the dataset.
        inference_time_seconds: Total inference time.

    Returns:
        EvaluationResult.
    """
    from ml.src.threshold import apply_threshold

    predictions = apply_threshold(scores, threshold)
    return compute_metrics(
        predictions, labels, n_days=n_days,
        inference_time_seconds=inference_time_seconds,
    )


def format_results(result: EvaluationResult) -> dict:
    """Format evaluation results as a plain dict for API responses.

    Metrics that are None (because labels are unavailable) are omitted
    or set to null rather than invented.
    """
    return {
        "precision": result.precision,
        "recall": result.recall,
        "f1_score": result.f1_score,
        "confusion_matrix": {
            "true_positives": result.confusion_matrix.true_positives,
            "false_positives": result.confusion_matrix.false_positives,
            "true_negatives": result.confusion_matrix.true_negatives,
            "false_negatives": result.confusion_matrix.false_negatives,
        },
        "support_anomalies": result.support_anomalies,
        "support_normal": result.support_normal,
        "n_predicted_anomalies": result.n_predicted_anomalies,
        "n_predicted_normal": result.n_predicted_normal,
        "false_alarms_per_day": result.false_alarms_per_day,
        "inference_time_seconds": result.inference_time_seconds,
        "has_labels": result.has_labels,
    }
