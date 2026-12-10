"""Isolation Forest baseline for anomaly detection.

Isolation Forest isolates anomalies by randomly partitioning the feature space.
Anomalies are easier to isolate (shorter average path length in the isolation
tree), so they receive higher anomaly scores.

This is a row-based (non-sequential) baseline: each observation is scored
independently. It does not model temporal order, serving as a quick
unsupervised baseline for comparison with the LSTM Autoencoder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


@dataclass
class IsolationForestResult:
    """Result from Isolation Forest detection."""

    scores: np.ndarray  # anomaly score per observation (higher = more anomalous)
    flags: np.ndarray  # boolean anomaly flags per observation
    threshold: float  # score threshold used for flagging
    model: IsolationForest  # fitted model (for saving/reuse)
    details: dict  # additional diagnostic information


def train_isolation_forest(
    X: np.ndarray,
    contamination: float = 0.05,
    n_estimators: int = 100,
    max_samples: str | int = "auto",
    random_state: int = 42,
) -> IsolationForest:
    """Train an Isolation Forest model on normal data.

    Args:
        X: 2D array of shape [n_samples, n_features].
        contamination: Expected proportion of anomalies (0.0 to 0.5).
        n_estimators: Number of isolation trees.
        max_samples: Number of samples to draw for each tree.
        random_state: Random seed for reproducibility.

    Returns:
        Fitted IsolationForest model.
    """
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X)
    return model


def predict_isolation_forest(
    model: IsolationForest,
    X: np.ndarray,
) -> IsolationForestResult:
    """Predict anomaly scores and flags using a fitted Isolation Forest.

    Args:
        model: Fitted IsolationForest model.
        X: 2D array of shape [n_samples, n_features].

    Returns:
        IsolationForestResult with scores, flags, and threshold.
    """
    # decision_function: higher = more normal, lower = more anomalous
    # We negate so higher = more anomalous for consistency
    raw_scores = model.decision_function(X)
    scores = -raw_scores  # higher = more anomalous

    # contamination-based threshold: the score at the contamination percentile
    threshold = np.percentile(scores, 100 * (1 - model.contamination))
    flags = scores > threshold

    return IsolationForestResult(
        scores=scores,
        flags=flags,
        threshold=float(threshold),
        model=model,
        details={
            "contamination": model.contamination,
            "n_estimators": model.n_estimators,
            "n_anomalies": int(flags.sum()),
        },
    )


def detect_isolation_forest(
    X: np.ndarray,
    contamination: float = 0.05,
    n_estimators: int = 100,
    random_state: int = 42,
) -> IsolationForestResult:
    """Train and predict in one step.

    Args:
        X: 2D array of shape [n_samples, n_features].
        contamination: Expected proportion of anomalies.
        n_estimators: Number of isolation trees.
        random_state: Random seed.

    Returns:
        IsolationForestResult.
    """
    model = train_isolation_forest(
        X, contamination=contamination, n_estimators=n_estimators,
        random_state=random_state,
    )
    return predict_isolation_forest(model, X)


def save_model(model: IsolationForest, path: str) -> None:
    """Save Isolation Forest model to disk using joblib."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str) -> IsolationForest:
    """Load Isolation Forest model from disk using joblib."""
    return joblib.load(path)


def detect_multivariate(
    df: pd.DataFrame,
    feature_columns: list[str],
    contamination: float = 0.05,
) -> IsolationForestResult:
    """Run Isolation Forest on a DataFrame's feature columns.

    Args:
        df: DataFrame with numeric features.
        feature_columns: List of feature column names.
        contamination: Expected proportion of anomalies.

    Returns:
        IsolationForestResult.
    """
    X = df[feature_columns].values.astype(np.float64)
    return detect_isolation_forest(X, contamination=contamination)
