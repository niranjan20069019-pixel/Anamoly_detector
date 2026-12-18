"""Random Forest anomaly detection adapter.

Wraps the Random Forest classifier for integration with the common
ModelAdapter interface and analysis pipeline.

IMPORTANT: Random Forest requires labelled training data (0=normal, 1=anomaly).
If no label column is found, this adapter refuses to train and reports itself
as UNAVAILABLE so the ensemble can proceed with other models.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve

from ml.src.model_adapter import (
    ModelAdapter,
    ModelPredictResult,
    ModelTrainResult,
    register_model,
)

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _make_lag_rolling_features(
    df: pd.DataFrame,
    feature_columns: list[str],
    lag_steps: int = 3,
    rolling_window: int = 5,
) -> tuple[pd.DataFrame, list[str]]:
    """Create lag and rolling statistical features.

    Returns (augmented_df, new_feature_names).
    Rows with NaN after feature generation are dropped.
    """
    df_feat = df[feature_columns].copy()
    new_cols: list[str] = []

    for col in feature_columns:
        for lag in range(1, lag_steps + 1):
            name = f"{col}_lag_{lag}"
            df_feat[name] = df_feat[col].shift(lag)
            new_cols.append(name)
        df_feat[f"{col}_roll_mean"] = df_feat[col].rolling(rolling_window).mean()
        df_feat[f"{col}_roll_std"] = df_feat[col].rolling(rolling_window).std()
        df_feat[f"{col}_diff_1"] = df_feat[col].diff(1)
        new_cols += [f"{col}_roll_mean", f"{col}_roll_std", f"{col}_diff_1"]

    all_cols = feature_columns + new_cols
    return df_feat[all_cols].copy(), all_cols


@register_model("random_forest")
class RandomForestAdapter(ModelAdapter):
    """ModelAdapter wrapping a RandomForestClassifier for anomaly detection.

    Availability is determined at training time:
    - available=True  → labelled data found, model trained.
    - available=False → no labels, model cannot be trained; predict returns
                        all-False flags with explanation.
    """

    UNAVAILABLE_REASON = (
        "Random Forest requires labelled training data with a binary label "
        "column (0=normal, 1=anomaly). No valid label column was found in "
        "this dataset. The model is UNAVAILABLE for this run."
    )

    SINGLE_CLASS_REASON = (
        "Labels exist, but the chronological training split contains only "
        "one class (all normal or all anomalous). Supervised training is "
        "impossible without leakage, so Random Forest is UNAVAILABLE for "
        "this run."
    )

    def _write_stub(self, model_path: str, metadata_path: str,
                    feature_columns: list[str], reason: str) -> None:
        metadata = {
            "available": False,
            "reason": reason,
            "feature_cols": list(feature_columns),
            "threshold": self.threshold,
        }
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        joblib.dump(None, model_path)
        self._available = False
        self._unavailable_reason = reason

    def __init__(
        self,
        threshold: float = 0.5,
        n_estimators: int = 200,
        max_depth: Optional[int] = 20,
        lag_steps: int = 3,
        rolling_window: int = 5,
        class_weight: str = "balanced",
    ):
        self.threshold = float(threshold)
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.lag_steps = int(lag_steps)
        self.rolling_window = int(rolling_window)
        self.class_weight = class_weight
        self._model: Optional[RandomForestClassifier] = None
        self._feature_cols: list[str] = []
        self._available: bool = False
        self._unavailable_reason: str = ""

    @property
    def name(self) -> str:
        return "random_forest"

    # ------------------------------------------------------------------ train

    def train(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        **kwargs,
    ) -> ModelTrainResult:
        """Train the Random Forest classifier on labelled data.

        Requires a binary label column. If unavailable, saves a stub artifact
        and marks the model as unavailable.
        """
        artifact_dir = kwargs.get("artifact_dir", "ml/artifacts/random_forest")
        os.makedirs(artifact_dir, exist_ok=True)
        model_path = os.path.join(artifact_dir, "random_forest_model.joblib")
        metadata_path = os.path.join(artifact_dir, "rf_metadata.json")

        # --- Find label column ---
        label_col = kwargs.get("label_col")
        if label_col is None:
            for c in ("is_anomaly", "anomaly", "attack", "label", "target"):
                if c in df.columns:
                    vals = df[c].dropna().unique()
                    if len(vals) == 2 and set(vals.tolist()).issubset({0, 1, 0.0, 1.0}):
                        label_col = c
                        break

        if label_col is None or label_col not in df.columns:
            # No labels → unavailable
            self._write_stub(model_path, metadata_path, feature_columns,
                             self.UNAVAILABLE_REASON)
            return ModelTrainResult(
                algorithm="random_forest",
                model_path=model_path,
                metadata_path=metadata_path,
                feature_columns=list(feature_columns),
                threshold=self.threshold,
                threshold_method="unavailable",
                metadata={"available": False, "reason": self.UNAVAILABLE_REASON,
                          "feature_cols": list(feature_columns)},
            )

        # --- Chronological split (60/20/20) ---
        n = len(df)
        train_end = int(n * 0.6)
        val_end = int(n * 0.8)
        df_train = df.iloc[:train_end].copy()
        df_val = df.iloc[train_end:val_end].copy()

        # --- Feature engineering (no leakage: fit only on train) ---
        df_train_feat, all_feat_cols = _make_lag_rolling_features(
            df_train, feature_columns, self.lag_steps, self.rolling_window
        )
        df_train_feat = df_train_feat.dropna()

        # Align labels to feature rows (after dropna)
        train_labels = df_train.loc[df_train_feat.index, label_col].values

        df_val_feat, _ = _make_lag_rolling_features(
            df_val, feature_columns, self.lag_steps, self.rolling_window
        )
        df_val_feat = df_val_feat.dropna()
        val_labels = df_val.loc[df_val_feat.index, label_col].values

        # Supervised training is only possible when the chronological training
        # split contains both classes. Otherwise report unavailable rather than
        # producing a degenerate single-class classifier.
        if len(np.unique(train_labels.astype(int))) < 2:
            self._write_stub(model_path, metadata_path, feature_columns,
                             self.SINGLE_CLASS_REASON)
            return ModelTrainResult(
                algorithm="random_forest",
                model_path=model_path,
                metadata_path=metadata_path,
                feature_columns=list(feature_columns),
                threshold=self.threshold,
                threshold_method="unavailable",
                metadata={"available": False, "reason": self.SINGLE_CLASS_REASON,
                          "feature_cols": list(feature_columns)},
            )

        # --- Train ---
        self._model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            class_weight=self.class_weight,
            random_state=42,
            n_jobs=-1,
        )
        self._model.fit(df_train_feat[all_feat_cols], train_labels.astype(int))
        self._feature_cols = all_feat_cols

        # --- Calibrate threshold on validation set ---
        if len(df_val_feat) > 0 and len(np.unique(val_labels)) == 2:
            val_proba = self._model.predict_proba(df_val_feat[all_feat_cols])[:, 1]
            prec, rec, thresholds = precision_recall_curve(
                val_labels.astype(int), val_proba
            )
            f1_scores = 2 * (prec * rec) / (prec + rec + 1e-8)
            best_idx = int(np.argmax(f1_scores))
            if best_idx < len(thresholds):
                self.threshold = float(thresholds[best_idx])

        # --- Save ---
        joblib.dump(self._model, model_path)
        metadata = {
            "available": True,
            "feature_cols": all_feat_cols,
            "sensor_features": list(feature_columns),
            "threshold": self.threshold,
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "lag_steps": self.lag_steps,
            "rolling_window": self.rolling_window,
            "label_col": label_col,
        }
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        self._available = True
        return ModelTrainResult(
            algorithm="random_forest",
            model_path=model_path,
            metadata_path=metadata_path,
            feature_columns=all_feat_cols,
            threshold=self.threshold,
            threshold_method="precision_recall_f1",
            metadata=metadata,
        )

    # ----------------------------------------------------------------- predict

    def predict(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        **kwargs,
    ) -> ModelPredictResult:
        """Run Random Forest inference.

        If model is unavailable, returns all-False flags with explanation.
        """
        t0 = time.time()
        n_rows = len(df)

        # Load from disk if model_path provided
        model_path = kwargs.get("model_path")
        metadata_path = kwargs.get("metadata_path")

        if metadata_path and os.path.exists(metadata_path):
            with open(metadata_path) as f:
                meta = json.load(f)
            if not meta.get("available", True):
                self._available = False
                self._unavailable_reason = meta.get("reason", self.UNAVAILABLE_REASON)
        
        if model_path and os.path.exists(model_path):
            obj = joblib.load(model_path)
            if obj is not None:
                self._model = obj
                if metadata_path and os.path.exists(metadata_path):
                    with open(metadata_path) as f:
                        meta = json.load(f)
                    self._feature_cols = meta.get("feature_cols", list(feature_columns))
                    self.threshold = float(meta.get("threshold", self.threshold))
                    feature_columns = meta.get("sensor_features", list(feature_columns))
                    self._available = meta.get("available", True)
                    self.lag_steps = meta.get("lag_steps", self.lag_steps)
                    self.rolling_window = meta.get("rolling_window", self.rolling_window)

        timestamps = (
            df[timestamp_column].astype(str).tolist()
            if timestamp_column in df.columns
            else [str(i) for i in range(n_rows)]
        )

        if not self._available or self._model is None:
            return ModelPredictResult(
                algorithm="random_forest",
                timestamps=timestamps,
                scores=[0.0] * n_rows,
                flags=[False] * n_rows,
                threshold=self.threshold,
                n_windows=n_rows,
                n_anomalies=0,
                inference_time_seconds=time.time() - t0,
                events=[],
            )

        # Feature engineering
        df_feat, all_feat_cols = _make_lag_rolling_features(
            df, feature_columns, self.lag_steps, self.rolling_window
        )
        # Fill NaN in engineered features with forward/backward fill
        df_feat = df_feat.ffill().bfill().fillna(0.0)

        # Use only columns the model was trained on (handle mismatches)
        common_cols = [c for c in self._feature_cols if c in df_feat.columns]
        if not common_cols:
            common_cols = [c for c in feature_columns if c in df_feat.columns]

        X = df_feat[common_cols].values.astype(np.float64)
        proba = self._model.predict_proba(X)
        if proba.shape[1] > 1:
            scores = proba[:, 1]
        else:
            # Degenerate single-class model: expose the single-class probability.
            scores = 1.0 - proba[:, 0]
        flags = scores >= self.threshold

        events = []
        for i, flag in enumerate(flags):
            if flag:
                events.append({
                    "timestamp": timestamps[i],
                    "anomaly_score": float(scores[i]),
                    "threshold": float(self.threshold),
                })

        return ModelPredictResult(
            algorithm="random_forest",
            timestamps=timestamps,
            scores=[float(s) for s in scores],
            flags=[bool(f) for f in flags],
            threshold=float(self.threshold),
            n_windows=n_rows,
            n_anomalies=int(flags.sum()),
            inference_time_seconds=time.time() - t0,
            events=events,
        )

    # ----------------------------------------------------------------- persist

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump(self._model, path)

    @classmethod
    def load(cls, path: str) -> "RandomForestAdapter":
        instance = cls()
        obj = joblib.load(path)
        if obj is not None:
            instance._model = obj
            instance._available = True
        return instance
