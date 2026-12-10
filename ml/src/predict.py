"""Inference for the LSTM Autoencoder.

Responsibilities:
- Load saved model weights, scaler, feature schema, window size, threshold.
- Preprocess input data using the saved scaler.
- Create sliding windows.
- Run reconstruction and compute MSE anomaly scores.
- Apply threshold to produce anomaly flags.
- Map scores and flags back to timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import torch

from ml.src.model import LSTMAutoencoder, reconstruction_error
from ml.src.preprocessing import load_scaler, transform_with_scaler
from ml.src.threshold import apply_threshold
from ml.src.windowing import make_windows


@dataclass
class PredictResult:
    """Result of anomaly detection inference."""

    timestamps: np.ndarray  # timestamps for each scored window
    scores: np.ndarray  # anomaly score per window
    flags: np.ndarray  # boolean anomaly flag per window
    threshold: float  # threshold used
    feature_columns: list[str]
    window_size: int
    n_windows: int
    n_anomalies: int
    inference_time_seconds: float


@dataclass
class ModelArtifacts:
    """Loaded model artifacts."""

    model: LSTMAutoencoder
    scaler: object
    feature_columns: list[str]
    window_size: int
    threshold: float
    metadata: dict


def load_artifacts(
    model_path: str,
    scaler_path: str,
    metadata_path: str,
    device: str = "cpu",
) -> ModelArtifacts:
    """Load model, scaler, and metadata from disk.

    Args:
        model_path: Path to saved model weights (.pt).
        scaler_path: Path to saved scaler (.joblib).
        metadata_path: Path to metadata JSON.
        device: Torch device for inference.

    Returns:
        ModelArtifacts with all loaded components.
    """
    import json

    model = LSTMAutoencoder.load(model_path, device=device)
    scaler = load_scaler(scaler_path)

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    feature_columns = metadata["feature_columns"]
    window_size = metadata["window_size"]
    threshold = metadata["threshold"]

    return ModelArtifacts(
        model=model,
        scaler=scaler,
        feature_columns=feature_columns,
        window_size=window_size,
        threshold=threshold,
        metadata=metadata,
    )


def predict(
    artifacts: ModelArtifacts,
    df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    device: str = "cpu",
) -> PredictResult:
    """Run anomaly detection inference on a DataFrame.

    Args:
        artifacts: Loaded model artifacts.
        df: Input DataFrame with timestamp and feature columns.
        timestamp_column: Name of the timestamp column.
        device: Torch device for inference.

    Returns:
        PredictResult with timestamps, scores, flags, and metadata.
    """
    import time

    model = artifacts.model
    scaler = artifacts.scaler
    feature_columns = artifacts.feature_columns
    window_size = artifacts.window_size
    threshold = artifacts.threshold

    model.eval()
    model.to(device)

    # Validate features exist
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    # Scale features using the saved scaler
    scaled = transform_with_scaler(scaler, df, feature_columns)

    # Create windows
    timestamps = df[timestamp_column].values
    window_result = make_windows(
        scaled.astype(np.float32),
        timestamps=timestamps,
        window_size=window_size,
        stride=1,
    )

    windows = window_result.windows
    end_timestamps = window_result.end_timestamps

    # Run inference in batches
    batch_size = 64
    all_scores = []
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            batch = windows[i : i + batch_size]
            x = torch.tensor(batch, dtype=torch.float32).to(device)
            reconstructed = model(x)
            errors = reconstruction_error(
                batch, reconstructed.cpu().numpy()
            )
            all_scores.extend(errors.tolist())

    scores = np.array(all_scores, dtype=np.float64)
    flags = apply_threshold(scores, threshold)

    n_anomalies = int(flags.sum())
    inference_time = 0.0  # will be set by caller if needed

    return PredictResult(
        timestamps=end_timestamps,
        scores=scores,
        flags=flags,
        threshold=threshold,
        feature_columns=feature_columns,
        window_size=window_size,
        n_windows=len(windows),
        n_anomalies=n_anomalies,
        inference_time_seconds=inference_time,
    )


def predict_with_timing(
    artifacts: ModelArtifacts,
    df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    device: str = "cpu",
) -> PredictResult:
    """Run inference with timing measurement."""
    import time

    start = time.time()
    result = predict(artifacts, df, timestamp_column, device)
    result.inference_time_seconds = time.time() - start
    return result


def get_anomaly_windows(
    result: PredictResult,
) -> list[dict]:
    """Extract anomaly events from a PredictResult.

    Returns a list of dicts with timestamp, score, and threshold for each
    flagged window, sorted by score descending.
    """
    anomaly_mask = result.flags
    anomaly_timestamps = result.timestamps[anomaly_mask]
    anomaly_scores = result.scores[anomaly_mask]

    events = []
    for ts, score in zip(anomaly_timestamps, anomaly_scores):
        events.append({
            "timestamp": str(ts),
            "anomaly_score": float(score),
            "threshold": float(result.threshold),
        })

    # Sort by score descending
    events.sort(key=lambda e: e["anomaly_score"], reverse=True)
    return events
