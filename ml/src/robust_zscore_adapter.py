"""Robust Z-Score detector adapter.

Wraps ``robust_zscore_detector_package.model.robust_zscore.RobustZScoreDetector``
so it can be trained, persisted, and invoked through the registered-model
pipeline in ``ml_service.py``.

Registered under the name ``"robust_zscore"`` via :data:`register_model`.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np
import pandas as pd

from ml.src.model_adapter import (
    ModelAdapter,
    ModelPredictResult,
    ModelTrainResult,
    register_model,
)

# Ensure the repo root (parent of ml/) is on sys.path so the standalone
# ``robust_zscore_detector_package`` is importable regardless of CWD.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from robust_zscore_detector_package.model.robust_zscore import RobustZScoreDetector  # noqa: E402


@register_model("robust_zscore")
class RobustZScoreAdapter(ModelAdapter):
    """ModelAdapter wrapper around RobustZScoreDetector."""

    def __init__(self, threshold: float = 3.5, sensors: Optional[list[str]] = None):
        self.threshold = float(threshold)
        self.sensors = list(sensors or [])
        self.detector = RobustZScoreDetector(threshold=self.threshold, sensors=self.sensors)
        self._baseline_path: Optional[str] = None

    @property
    def name(self) -> str:
        return "robust_zscore"

    # ------------------------------------------------------------------ train

    def train(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        **kwargs,
    ) -> ModelTrainResult:
        """Fit median/MAD baselines on normal data and persist to JSON."""
        label_col = kwargs.get("label_col")
        artifact_dir = kwargs.get("artifact_dir", "ml/artifacts")
        os.makedirs(artifact_dir, exist_ok=True)

        self.detector = RobustZScoreDetector(
            threshold=float(kwargs.get("threshold", self.threshold)),
            sensors=list(feature_columns),
        )
        self.detector.fit(df, label_col=label_col)

        self._baseline_path = os.path.join(artifact_dir, "robust_zscore_baseline.json")
        self.detector.save_baseline_to_json(self._baseline_path)

        self.sensors = list(feature_columns)

        return ModelTrainResult(
            algorithm="robust_zscore",
            model_path=self._baseline_path,
            scaler_path=None,
            metadata_path=self._baseline_path,
            feature_columns=list(feature_columns),
            window_size=None,
            threshold=self.detector.threshold,
            threshold_method="modified_z_score_mad",
            metadata={
                "medians": self.detector.medians,
                "mads": self.detector.mads,
                "sensors": list(feature_columns),
                "label_col": label_col,
            },
        )

    # ----------------------------------------------------------------- predict

    def predict(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        **kwargs,
    ) -> ModelPredictResult:
        """Load baseline, compute modified z-scores, and flag anomalies."""
        baseline_path = kwargs.get("model_path") or self._baseline_path
        if baseline_path is None or not os.path.exists(baseline_path):
            raise ValueError("No baseline found. Train the model first or pass model_path.")

        detector = RobustZScoreDetector(
            threshold=float(kwargs.get("threshold", self.threshold)),
            sensors=list(feature_columns),
        )
        detector.load_baseline_from_json(baseline_path)
        detector.sensors = list(feature_columns)

        df_out = detector.transform(df.copy())

        z_cols = [f"{s}_ZScore" for s in feature_columns if f"{s}_ZScore" in df_out.columns]
        if z_cols:
            scores = df_out[z_cols].abs().max(axis=1).to_numpy(dtype=np.float64)
        else:
            scores = np.zeros(len(df), dtype=np.float64)

        if "Predicted_Anomaly" in df_out.columns:
            flags = df_out["Predicted_Anomaly"].to_numpy(dtype=bool)
        else:
            flags = np.zeros(len(df), dtype=bool)

        if timestamp_column in df.columns:
            timestamps = df[timestamp_column].astype(str).tolist()
        else:
            timestamps = [str(i) for i in range(len(df))]

        events = []
        for i, flag in enumerate(flags):
            if flag:
                events.append(
                    {
                        "timestamp": timestamps[i],
                        "anomaly_score": float(scores[i]),
                        "threshold": float(detector.threshold),
                    }
                )

        return ModelPredictResult(
            algorithm="robust_zscore",
            timestamps=timestamps,
            scores=[float(s) for s in scores],
            flags=[bool(f) for f in flags],
            threshold=float(detector.threshold),
            window_size=None,
            n_windows=len(df),
            n_anomalies=int(flags.sum()),
            inference_time_seconds=None,
            events=events,
        )

    # ----------------------------------------------------------------- persist

    def save(self, path: str) -> None:
        if not self.detector.medians:
            raise ValueError("Nothing to save: detector has not been fitted.")
        self.detector.save_baseline_to_json(path)

    @classmethod
    def load(cls, path: str) -> "RobustZScoreAdapter":
        instance = cls()
        instance.detector.load_baseline_from_json(path)
        instance.detector.sensors = list(instance.detector.medians.keys())
        instance.sensors = list(instance.detector.medians.keys())
        instance._baseline_path = path
        return instance
