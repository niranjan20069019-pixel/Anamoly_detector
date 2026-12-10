"""ML service: bridge between FastAPI and the ml/src modules.

Responsibilities:
- Load and validate uploaded CSV datasets (ml.src.data_loader).
- Preprocess chronologically with train/val/test split (ml.src.preprocessing).
- Train the LSTM Autoencoder (ml.src.train) or run Isolation Forest /
  statistical baselines (ml.src.isolation_forest, ml.src.baselines).
- Run inference using saved artifacts (ml.src.predict).
- Evaluate results against ground-truth labels (ml.src.evaluate).
- Persist model artifacts and evaluation metrics.

No data leakage: the scaler is fit on training data only; labels are never
used as input features; anomaly scores are never described as probabilities.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from ml.src.baselines import detect_multivariate as detect_statistical
from ml.src.data_loader import load_csv
from ml.src.ensemble import DEFAULT_WEIGHTS, EnsembleEngine, ModelPrediction
from ml.src.evaluate import compute_metrics_from_scores, format_results
from ml.src.isolation_forest import detect_isolation_forest
from ml.src.model_adapter import (
    ModelAdapter,
    ModelPredictResult,
    ModelTrainResult,
    get_model,
    list_models,
)
from ml.src.preprocessing import preprocess_pipeline, save_scaler
from ml.src.predict import (
    ModelArtifacts,
    get_anomaly_windows,
    load_artifacts,
    predict_with_timing,
)
from ml.src.robust_zscore_adapter import RobustZScoreAdapter  # noqa: F401  (triggers registration)
from ml.src.train import train_lstm_autoencoder, train_from_preprocessing
from ml.src.usad import train_usad as train_usad_fn, predict_usad as predict_usad_fn
from ml.src.anomaly_assessment import AnomalyAssessmentEngine, AssessmentConfig
from ml.src.windowing import make_windows, make_windows_from_dataframe


class MLService:
    """Orchestrates training and inference for anomaly detection."""

    def __init__(self, artifact_dir: str = "ml/artifacts"):
        # Resolve artifact directory relative to the project root so behavior
        # is independent of the current working directory.
        p = Path(artifact_dir)
        if not p.is_absolute():
            p = Path(__file__).resolve().parents[3] / p
        self.artifact_dir = str(p.resolve())
        os.makedirs(self.artifact_dir, exist_ok=True)

    # ------------------------------------------------------------------ load

    def load_dataset(
        self,
        stored_path: str,
        timestamp_column: str = "timestamp",
        feature_columns: Optional[list[str]] = None,
    ) -> tuple[pd.DataFrame, dict]:
        """Load and validate a CSV dataset.

        Returns the cleaned DataFrame and a metadata dict.
        """
        result = load_csv(
            path=stored_path,
            timestamp_column=timestamp_column,
            feature_columns=feature_columns,
        )
        if not result.is_valid:
            raise ValueError("; ".join(result.error_messages))

        meta = {
            "timestamp_column": result.timestamp_column,
            "feature_columns": result.feature_columns,
            "label_column": result.label_column,
            "row_count": result.row_count,
            "column_info": result.column_info,
            "missing_value_counts": result.missing_value_counts,
            "duplicate_timestamps": result.duplicate_timestamps,
            "invalid_timestamps": result.invalid_timestamps,
        }
        return result.dataframe, meta

    # ----------------------------------------------------------------- train

    def train_lstm(
        self,
        df: pd.DataFrame,
        timestamp_column: str,
        feature_columns: list[str],
        run_tag: str = "run",
    ) -> dict:
        """Train an LSTM Autoencoder on the dataset.

        Steps:
        1. Preprocess (missing values, chronological split, scaler fit on train).
        2. Create sliding windows (size 30).
        3. Train on normal train windows.
        4. Calibrate threshold from validation reconstruction errors.
        5. Save model weights, scaler, feature schema, window size, threshold.

        Returns a result dict with artifacts paths, threshold, and metrics.
        """
        # Preprocess: chronological split, scaler fit on train only
        prep = preprocess_pipeline(df, feature_columns)

        train_scaled = prep.train_scaled
        val_scaled = prep.val_scaled

        # Sliding windows
        train_win = make_windows(train_scaled, window_size=30, stride=1)
        val_win = make_windows(val_scaled, window_size=30, stride=1)

        if len(train_win.windows) == 0:
            raise ValueError("Not enough training rows to form windows (need > window_size).")

        # Train LSTM Autoencoder
        train_result = train_lstm_autoencoder(
            train_windows=train_win.windows,
            val_windows=val_win.windows if len(val_win.windows) > 0 else train_win.windows,
            feature_columns=feature_columns,
            artifact_dir=self.artifact_dir,
        )

        # Save scaler separately for record
        scaler_path = os.path.join(self.artifact_dir, f"scaler_{run_tag}.joblib")
        save_scaler(prep.scaler, scaler_path)

        # Load metadata written by training
        metadata_path = train_result.metadata_path
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        return {
            "algorithm": "lstm_autoencoder",
            "model_path": train_result.model_path,
            "scaler_path": scaler_path,
            "metadata_path": metadata_path,
            "feature_columns": feature_columns,
            "window_size": train_result.window_size,
            "threshold": train_result.threshold,
            "threshold_method": train_result.threshold_method,
            "best_val_loss": train_result.best_val_loss,
            "metadata": metadata,
        }

    def train_isolation_forest(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        contamination: float = 0.05,
    ) -> dict:
        """Train an Isolation Forest on the full feature matrix."""
        X = df[feature_columns].values.astype(np.float64)
        result = detect_isolation_forest(
            X, contamination=contamination, n_estimators=100, random_state=42
        )

        model_path = os.path.join(self.artifact_dir, "isolation_forest.joblib")
        from ml.src.isolation_forest import save_model as save_if

        save_if(result.model, model_path)

        return {
            "algorithm": "isolation_forest",
            "model_path": model_path,
            "feature_columns": feature_columns,
            "window_size": None,
            "threshold": result.threshold,
            "threshold_method": f"contamination_{contamination}",
            "n_anomalies": int(result.flags.sum()),
            "metadata": result.details,
        }

    def train_robust_zscore(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        label_col: Optional[str] = None,
        threshold: float = 3.5,
        artifact_dir: Optional[str] = None,
    ) -> dict:
        """Train a Robust Z-Score detector (fit median/MAD baselines).

        The detector is fit on normal rows (where ``label_col == 0``, if
        provided) and the baseline (medians/MADs) is persisted to JSON.
        """
        if artifact_dir is None:
            artifact_dir = self.artifact_dir

        adapter_cls = get_model("robust_zscore")
        adapter = adapter_cls(threshold=threshold)
        trained: ModelTrainResult = adapter.train(
            df,
            feature_columns,
            timestamp_column=timestamp_column,
            label_col=label_col,
            artifact_dir=artifact_dir,
        )
        adapter.save(trained.model_path)

        return {
            "algorithm": "robust_zscore",
            "model_path": trained.model_path,
            "scaler_path": None,
            "metadata_path": trained.metadata_path,
            "feature_columns": trained.feature_columns,
            "window_size": None,
            "threshold": trained.threshold,
            "threshold_method": trained.threshold_method,
            "metadata": trained.metadata,
        }

    # ----------------------------------------------------------------- predict

    def predict_lstm(
        self,
        df: pd.DataFrame,
        timestamp_column: str,
        model_path: str,
        scaler_path: str,
        metadata_path: str,
    ) -> dict:
        """Run LSTM Autoencoder inference using saved artifacts."""
        artifacts = load_artifacts(
            model_path=model_path,
            scaler_path=scaler_path,
            metadata_path=metadata_path,
            device="cpu",
        )

        result = predict_with_timing(
            artifacts=artifacts,
            df=df,
            timestamp_column=timestamp_column,
            device="cpu",
        )

        events = [
            {
                "timestamp": str(e["timestamp"]),
                "anomaly_score": float(e["anomaly_score"]),
                "threshold": float(e["threshold"]),
            }
            for e in get_anomaly_windows(result)
        ]

        return {
            "algorithm": "lstm_autoencoder",
            "timestamps": [str(t) for t in result.timestamps],
            "scores": [float(s) for s in result.scores],
            "flags": [bool(f) for f in result.flags],
            "threshold": float(result.threshold),
            "window_size": result.window_size,
            "n_windows": result.n_windows,
            "n_anomalies": result.n_anomalies,
            "inference_time_seconds": result.inference_time_seconds,
            "events": events,
        }

    def predict_isolation_forest(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        model_path: str,
        timestamp_column: str = "timestamp",
        contamination: float = 0.05,
    ) -> dict:
        """Run Isolation Forest inference."""
        from ml.src.isolation_forest import load_model as load_if, predict_isolation_forest

        model = load_if(model_path)
        X = df[feature_columns].values.astype(np.float64)
        result = predict_isolation_forest(model, X)

        timestamps = (
            df[timestamp_column].values if timestamp_column in df.columns else []
        )
        events = []
        for i, flag in enumerate(result.flags):
            if flag:
                events.append(
                    {
                        "timestamp": str(timestamps[i]) if len(timestamps) else str(i),
                        "anomaly_score": float(result.scores[i]),
                        "threshold": float(result.threshold),
                    }
                )

        return {
            "algorithm": "isolation_forest",
            "scores": [float(s) for s in result.scores],
            "flags": [bool(f) for f in result.flags],
            "threshold": float(result.threshold),
            "n_anomalies": int(result.flags.sum()),
            "events": events,
        }

    def predict_statistical(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        method: str = "rolling_zscore",
        **kwargs,
    ) -> dict:
        """Run a statistical baseline on each feature independently."""
        results = detect_statistical(df, feature_columns, method=method, **kwargs)

        # Combine flags across features: a row is anomalous if any feature flags it
        n_rows = len(df)
        combined_flags = np.zeros(n_rows, dtype=bool)
        per_feature = {}
        all_scores: list[float] = []

        for col, stat_result in results.items():
            per_feature[col] = {
                "scores": [float(s) for s in stat_result.scores],
                "flags": [bool(f) for f in stat_result.flags],
                "threshold": float(stat_result.threshold),
                "details": stat_result.details,
            }
            combined_flags |= stat_result.flags
            # Use mean score across features as the row score
            all_scores.append(stat_result.scores)

        if all_scores:
            row_scores = np.mean(np.stack(all_scores), axis=0)
        else:
            row_scores = np.zeros(n_rows)

        events = []
        timestamps = df["timestamp"].values if "timestamp" in df.columns else []
        for i, flag in enumerate(combined_flags):
            if flag:
                events.append(
                    {
                        "timestamp": str(timestamps[i]) if len(timestamps) else str(i),
                        "anomaly_score": float(row_scores[i]),
                        "threshold": 0.0,
                    }
                )

        return {
            "algorithm": method,
            "scores": [float(s) for s in row_scores],
            "flags": [bool(f) for f in combined_flags],
            "threshold": 0.0,
            "n_anomalies": int(combined_flags.sum()),
            "events": events,
            "per_feature": per_feature,
        }

    def predict_robust_zscore(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        model_path: Optional[str] = None,
        threshold: Optional[float] = None,
    ) -> dict:
        """Run Robust Z-Score inference using a saved baseline JSON."""
        adapter_cls = get_model("robust_zscore")
        if model_path:
            adapter = adapter_cls.load(model_path)
        else:
            adapter = adapter_cls(threshold=threshold or 3.5)

        kwargs: dict = {}
        if threshold is not None:
            kwargs["threshold"] = threshold
        if model_path:
            kwargs["model_path"] = model_path

        prediction: ModelPredictResult = adapter.predict(
            df,
            feature_columns,
            timestamp_column=timestamp_column,
            **kwargs,
        )

        return {
            "algorithm": "robust_zscore",
            "timestamps": prediction.timestamps,
            "scores": prediction.scores,
            "flags": prediction.flags,
            "threshold": prediction.threshold,
            "window_size": None,
            "n_windows": prediction.n_windows,
            "n_anomalies": prediction.n_anomalies,
            "inference_time_seconds": prediction.inference_time_seconds,
            "events": prediction.events,
        }

    # ----------------------------------------------------------------- USAD

    def train_usad(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        window_size: int = 30,
        artifact_dir: Optional[str] = None,
    ) -> dict:
        """Train USAD on normal windows and calibrate threshold on val windows."""
        if artifact_dir is None:
            artifact_dir = self.artifact_dir

        prep = preprocess_pipeline(df, feature_columns)
        train_scaled = prep.train_scaled
        val_scaled = prep.val_scaled

        train_win = make_windows(train_scaled, window_size=window_size, stride=1)
        val_win = make_windows(val_scaled, window_size=window_size, stride=1)

        if len(train_win.windows) == 0:
            raise ValueError("Not enough training rows to form windows.")

        result = train_usad_fn(
            train_windows=train_win.windows,
            val_windows=val_win.windows if len(val_win.windows) > 0 else train_win.windows,
            feature_columns=feature_columns,
            artifact_dir=artifact_dir,
        )
        return {
            "algorithm": "usad",
            "model_path": result["model_path"],
            "scaler_path": None,
            "metadata_path": result["metadata_path"],
            "feature_columns": feature_columns,
            "window_size": window_size,
            "threshold": result["threshold"],
            "threshold_method": result["threshold_method"],
            "metadata": result["metadata"],
        }

    def predict_usad(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        model_path: Optional[str] = None,
        metadata_path: Optional[str] = None,
        window_size: int = 30,
    ) -> dict:
        """Run USAD inference on raw DataFrame (windows created internally)."""
        if not model_path or not metadata_path:
            raise ValueError("USAD requires model_path and metadata_path.")

        prep = preprocess_pipeline(df, feature_columns)
        full_scaled = prep.scaler.transform(df[feature_columns].values)
        timestamps = df[timestamp_column].values if timestamp_column in df.columns else None

        win = make_windows(
            full_scaled, timestamps=timestamps, window_size=window_size, stride=1
        )

        return predict_usad_fn(
            model_path=model_path,
            metadata_path=metadata_path,
            df_windows=win.windows,
            end_timestamps=win.end_timestamps,
        )

    # ----------------------------------------------------------------- ensemble

    def run_ensemble_detection(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        model_artifacts: Optional[dict[str, dict]] = None,
        weights: Optional[dict[str, float]] = None,
        train_missing: bool = True,
        artifact_dir: Optional[str] = None,
    ) -> dict:
        """Run all available models, combine via the ensemble engine, and assess.

        model_artifacts: dict mapping algorithm -> {"model_path": ..., "metadata_path": ..., ...}
        for models that should use saved artifacts instead of training fresh.
        """
        if artifact_dir is None:
            artifact_dir = self.artifact_dir

        prep = preprocess_pipeline(df, feature_columns)
        full_scaled = prep.scaler.transform(df[feature_columns].values)
        timestamps = df[timestamp_column].values if timestamp_column in df.columns else None

        model_predictions: dict[str, ModelPrediction] = {}
        model_artifacts = model_artifacts or {}

        # --- robust_zscore (registered adapter) ---
        try:
            rz = model_artifacts.get("robust_zscore") or {}
            rz_result = self.predict_robust_zscore(
                df=df,
                feature_columns=feature_columns,
                timestamp_column=timestamp_column,
                model_path=rz.get("model_path"),
                threshold=rz.get("threshold"),
            )
            model_predictions["robust_zscore"] = ModelPrediction(
                algorithm="robust_zscore",
                timestamps=rz_result["timestamps"],
                scores=rz_result["scores"],
                flags=rz_result["flags"],
                threshold=rz_result["threshold"],
                n_anomalies=rz_result["n_anomalies"],
            )
        except Exception as exc:  # noqa: BLE001
            print(f"robust_zscore unavailable: {exc}")

        # --- isolation_forest ---
        try:
            iforest_art = model_artifacts.get("isolation_forest") or {}
            if iforest_art.get("model_path"):
                from ml.src.isolation_forest import load_model as load_if, predict_isolation_forest
                model = load_if(iforest_art["model_path"])
                X = df[feature_columns].values.astype(np.float64)
                res = predict_isolation_forest(model, X)
                ts = (
                    df[timestamp_column].astype(str).tolist()
                    if timestamp_column in df.columns
                    else [str(i) for i in range(len(df))]
                )
                model_predictions["isolation_forest"] = ModelPrediction(
                    algorithm="isolation_forest",
                    timestamps=ts,
                    scores=[float(s) for s in res.scores],
                    flags=[bool(f) for f in res.flags],
                    threshold=res.threshold,
                    n_anomalies=int(res.flags.sum()),
                )
        except Exception as exc:  # noqa: BLE001
            print(f"isolation_forest unavailable: {exc}")

        # --- lstm_autoencoder ---
        try:
            lstm_art = model_artifacts.get("lstm_autoencoder") or {}
            if lstm_art.get("model_path") and lstm_art.get("scaler_path") and lstm_art.get("metadata_path"):
                lstm_result = self.predict_lstm(
                    df=df,
                    timestamp_column=timestamp_column,
                    model_path=lstm_art["model_path"],
                    scaler_path=lstm_art["scaler_path"],
                    metadata_path=lstm_art["metadata_path"],
                )
                model_predictions["lstm_autoencoder"] = ModelPrediction(
                    algorithm="lstm_autoencoder",
                    timestamps=lstm_result["timestamps"],
                    scores=lstm_result["scores"],
                    flags=lstm_result["flags"],
                    threshold=lstm_result["threshold"],
                    n_anomalies=lstm_result["n_anomalies"],
                )
        except Exception as exc:  # noqa: BLE001
            print(f"lstm_autoencoder unavailable: {exc}")

        # --- usad ---
        try:
            usad_art = model_artifacts.get("usad") or {}
            if usad_art.get("model_path") and usad_art.get("metadata_path"):
                usad_result = self.predict_usad(
                    df=df,
                    feature_columns=feature_columns,
                    timestamp_column=timestamp_column,
                    model_path=usad_art["model_path"],
                    metadata_path=usad_art["metadata_path"],
                    window_size=usad_art.get("window_size", 30),
                )
                model_predictions["usad"] = ModelPrediction(
                    algorithm="usad",
                    timestamps=usad_result["timestamps"],
                    scores=usad_result["scores"],
                    flags=usad_result["flags"],
                    threshold=usad_result["threshold"],
                    n_anomalies=usad_result["n_anomalies"],
                )
        except Exception as exc:  # noqa: BLE001
            print(f"usad unavailable: {exc}")

        if not model_predictions:
            raise ValueError("No models available for ensemble detection.")

        # --- ensemble ---
        engine = EnsembleEngine(weights=weights or DEFAULT_WEIGHTS)
        ensemble_result = engine.predict(model_predictions)

        # --- anomaly assessment (use aligned per-model flags) ---
        responsible = {
            i: [
                alg for alg, pred in ensemble_result.model_predictions.items()
                if i < len(pred.flags) and pred.flags[i]
            ]
            for i in range(len(ensemble_result.timestamps))
        }
        assess_engine = AnomalyAssessmentEngine()
        labels = (
            df["is_anomaly"].values if "is_anomaly" in df.columns else None
        )
        # Aligned results correspond to the trailing rows of df (window-aligned
        # models start at row window_size-1). Slice df so assessment indexing
        # matches the aligned timestamps.
        offset = len(df) - len(ensemble_result.timestamps)
        df_assess = df.iloc[offset:].reset_index(drop=True)
        labels_assess = (
            labels[offset:] if labels is not None else None
        )
        assessments = assess_engine.assess_events(
            timestamps=ensemble_result.timestamps,
            ensemble_scores=ensemble_result.weighted_scores,
            model_agreement=ensemble_result.agreement,
            df=df_assess,
            feature_columns=feature_columns,
            responsible_models=responsible,
            timestamp_column=timestamp_column,
        )

        return {
            "algorithm": "ensemble",
            "timestamps": ensemble_result.timestamps,
            "weighted_scores": ensemble_result.weighted_scores,
            "flags": ensemble_result.flags,
            "threshold": ensemble_result.threshold,
            "agreement": ensemble_result.agreement,
            "n_anomalies": ensemble_result.n_anomalies,
            "weights": ensemble_result.weights,
            "normalized_scores": ensemble_result.normalized_scores,
            "model_predictions": {
                alg: {
                    "scores": pred.scores,
                    "flags": pred.flags,
                    "threshold": pred.threshold,
                    "n_anomalies": pred.n_anomalies,
                }
                for alg, pred in ensemble_result.model_predictions.items()
            },
            "assessments": [
                {
                    "timestamp": a.timestamp,
                    "sensor": a.sensor,
                    "sensor_value": a.sensor_value,
                    "ensemble_score": a.ensemble_score,
                    "model_agreement": a.model_agreement,
                    "category": a.category,
                    "severity": a.severity,
                    "confidence": a.confidence,
                    "responsible_models": a.responsible_models,
                    "explanation": a.explanation,
                    "is_sensor_fault": a.is_sensor_fault,
                }
                for a in assessments
            ],
            "labels": [int(l) for l in labels] if labels is not None else None,
        }

    # =====================================================================
    # EMPTY SPACE FOR MODEL INTEGRATION (registry-based)
    # =====================================================================
    # To integrate a custom model end-to-end:
    #   1. Implement a ModelAdapter subclass and register it with
    #      @register_model("my_model") in ml/src/model_adapter.py
    #   2. Call train_registered_model(...) / predict_registered_model(...)
    #      from the analysis pipeline (see analysis_service.py).
    #
    # Example dispatch (uncomment and adapt)::
    #
    #     elif algorithm == "my_custom_model":
    #         adapter_cls = get_model(algorithm)
    #         adapter = adapter_cls()
    #         trained = self.train_registered_model(adapter, df, ...)
    #         prediction = self.predict_registered_model(
    #             adapter, df, trained.model_path, ...
    #         )
    # ---------------------------------------------------------------------
    # END OF EMPTY SPACE
    # =====================================================================

    def train_registered_model(
        self,
        adapter: ModelAdapter,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        artifact_dir: Optional[str] = None,
        **kwargs,
    ) -> dict:
        """Train a registered ModelAdapter and return a serializable result dict."""
        if artifact_dir is None:
            artifact_dir = self.artifact_dir

        result: ModelTrainResult = adapter.train(
            df, feature_columns, timestamp_column=timestamp_column, **kwargs
        )
        adapter.save(result.model_path)

        return {
            "algorithm": result.algorithm,
            "model_path": result.model_path,
            "scaler_path": result.scaler_path,
            "metadata_path": result.metadata_path,
            "feature_columns": result.feature_columns,
            "window_size": result.window_size,
            "threshold": result.threshold,
            "threshold_method": result.threshold_method,
            "metadata": result.metadata,
        }

    def predict_registered_model(
        self,
        adapter: ModelAdapter,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        **kwargs,
    ) -> dict:
        """Run inference with a registered ModelAdapter and return a result dict."""
        result: ModelPredictResult = adapter.predict(
            df, feature_columns, timestamp_column=timestamp_column, **kwargs
        )

        return {
            "algorithm": result.algorithm,
            "timestamps": result.timestamps,
            "scores": result.scores,
            "flags": result.flags,
            "threshold": result.threshold,
            "window_size": result.window_size,
            "n_windows": result.n_windows,
            "n_anomalies": result.n_anomalies,
            "inference_time_seconds": result.inference_time_seconds,
            "events": result.events,
        }

    # ----------------------------------------------------------------- evaluate

    def evaluate(
        self,
        flags: np.ndarray,
        labels: np.ndarray,
        n_days: Optional[float] = None,
        inference_time_seconds: Optional[float] = None,
    ) -> dict:
        """Evaluate predictions against ground-truth labels.

        Returns label-based metrics only when labels contain both classes;
        otherwise returns detection statistics with null precision/recall/F1.
        """
        labels_arr = np.asarray(labels, dtype=int)
        result = compute_metrics_from_scores(
            scores=np.asarray(flags, dtype=float),
            labels=labels_arr,
            threshold=0.0,
            n_days=n_days,
            inference_time_seconds=inference_time_seconds,
        )
        return format_results(result)

    # ----------------------------------------------------------------- severity

    @staticmethod
    def _severity(score: float, threshold: float) -> str:
        if score > threshold * 2:
            return "high"
        if score > threshold * 1.5:
            return "medium"
        return "low"
