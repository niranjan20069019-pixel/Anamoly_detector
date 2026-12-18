"""ML service: bridge between FastAPI and the ml/src modules.

Orchestrates training and inference for all six models:
  1. Robust Z-Score (statistical)
  2. Isolation Forest (unsupervised)
  3. LSTM Autoencoder (temporal reconstruction)
  4. USAD (adversarial multivariate)
  5. Random Forest (supervised, requires labels)
  6. LSTM Forecasting (separate contract, not anomaly detection)

No data leakage: scalers fit on training data only; labels never used as
input features; anomaly scores never described as probabilities.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional

import joblib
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
from ml.src.robust_zscore_adapter import RobustZScoreAdapter  # registers "robust_zscore"
from ml.src.random_forest_adapter import RandomForestAdapter   # registers "random_forest"
from ml.src.train import train_lstm_autoencoder, train_from_preprocessing
from ml.src.usad import train_usad as train_usad_fn, predict_usad as predict_usad_fn
from ml.src.anomaly_assessment import AnomalyAssessmentEngine, AssessmentConfig
from ml.src.windowing import make_windows, make_windows_from_dataframe
from ml.src.lstm_forecasting_adapter import (
    train_lstm_forecaster,
    predict_lstm_forecaster,
)


class MLService:
    """Orchestrates training and inference for all anomaly detection models."""

    # In-process cache: maps artifact path -> loaded model object
    _model_cache: dict = {}

    # Maximum number of overlapping training windows fed to deep models.
    # Windows overlap heavily (stride 1); beyond this count training time
    # grows linearly with dataset size with negligible accuracy change, so
    # we subsample evenly spaced windows for training while keeping the full
    # validation set for threshold calibration.
    MAX_TRAIN_WINDOWS = 4000

    @classmethod
    def _cap_training_windows(cls, windows: np.ndarray) -> np.ndarray:
        n = len(windows)
        cap = cls.MAX_TRAIN_WINDOWS
        if n <= cap:
            return windows
        idx = np.linspace(0, n - 1, cap).astype(int)
        idx = np.unique(idx)
        return windows[idx]

    def __init__(self, artifact_dir: str = "ml/artifacts"):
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
        }
        return result.dataframe, meta

    # ----------------------------------------------------------------- train

    def train_lstm(self, df, timestamp_column, feature_columns, run_tag="run") -> dict:
        prep = preprocess_pipeline(df, feature_columns)
        from ml.src.windowing import make_windows
        train_win = make_windows(prep.train_scaled, window_size=30, stride=1)
        val_win = make_windows(prep.val_scaled, window_size=30, stride=1)
        if len(train_win.windows) == 0:
            raise ValueError("Not enough training rows to form windows.")
        train_result = train_lstm_autoencoder(
            train_windows=self._cap_training_windows(train_win.windows),
            val_windows=val_win.windows if len(val_win.windows) > 0 else train_win.windows,
            feature_columns=feature_columns,
            artifact_dir=self.artifact_dir,
        )
        scaler_path = os.path.join(self.artifact_dir, f"scaler_{run_tag}.joblib")
        save_scaler(prep.scaler, scaler_path)
        # Also write the canonical ensemble scaler name so that ensemble runs
        # can reuse artifacts from any LSTM training run instead of retraining.
        canonical_scaler = os.path.join(self.artifact_dir, "scaler_ensemble.joblib")
        if os.path.abspath(canonical_scaler) != os.path.abspath(scaler_path):
            save_scaler(prep.scaler, canonical_scaler)
        # Invalidate any cached LSTM artifacts since model was just retrained
        MLService._model_cache.pop(f"lstm:{train_result.model_path}", None)
        return {
            "algorithm": "lstm_autoencoder",
            "model_path": train_result.model_path,
            "scaler_path": scaler_path,
            "metadata_path": train_result.metadata_path,
            "feature_columns": feature_columns,
            "window_size": train_result.window_size,
            "threshold": train_result.threshold,
            "threshold_method": train_result.threshold_method,
        }

    def train_isolation_forest(self, df, feature_columns, contamination=0.05) -> dict:
        X = df[feature_columns].values.astype(np.float64)
        result = detect_isolation_forest(X, contamination=contamination, n_estimators=50, random_state=42)
        model_path = os.path.join(self.artifact_dir, "isolation_forest.joblib")
        from ml.src.isolation_forest import save_model as save_if
        save_if(result.model, model_path)
        return {
            "algorithm": "isolation_forest",
            "model_path": model_path,
            "feature_columns": feature_columns,
            "threshold": result.threshold,
        }

    def train_robust_zscore(self, df, feature_columns, timestamp_column="timestamp",
                             label_col=None, threshold=3.5, artifact_dir=None) -> dict:
        if artifact_dir is None:
            artifact_dir = self.artifact_dir
        adapter_cls = get_model("robust_zscore")
        adapter = adapter_cls(threshold=threshold)
        trained = adapter.train(df, feature_columns, timestamp_column=timestamp_column,
                                label_col=label_col, artifact_dir=artifact_dir)
        adapter.save(trained.model_path)
        return {
            "algorithm": "robust_zscore",
            "model_path": trained.model_path,
            "metadata_path": trained.metadata_path,
            "feature_columns": trained.feature_columns,
            "threshold": trained.threshold,
        }

    def train_usad(self, df, feature_columns, timestamp_column="timestamp",
                   window_size=30, artifact_dir=None) -> dict:
        if artifact_dir is None:
            artifact_dir = self.artifact_dir
        prep = preprocess_pipeline(df, feature_columns)
        train_win = make_windows(prep.train_scaled, window_size=window_size, stride=1)
        val_win = make_windows(prep.val_scaled, window_size=window_size, stride=1)
        if len(train_win.windows) == 0:
            raise ValueError("Not enough training rows to form windows for USAD.")
        result = train_usad_fn(
            train_windows=self._cap_training_windows(train_win.windows),
            val_windows=val_win.windows if len(val_win.windows) > 0 else train_win.windows,
            feature_columns=feature_columns,
            artifact_dir=artifact_dir,
        )
        # Persist the training-fitted scaler next to the model so inference
        # reuses training statistics instead of re-fitting on scoring data
        # (which would silently shift the input distribution).
        scaler_path = os.path.join(artifact_dir, "usad_scaler.joblib")
        save_scaler(prep.scaler, scaler_path)
        try:
            with open(result["metadata_path"], "r") as _f:
                _meta = json.load(_f)
            _meta["scaler_path"] = scaler_path
            with open(result["metadata_path"], "w") as _f:
                json.dump(_meta, _f, indent=2)
            result["scaler_path"] = scaler_path
        except Exception:
            pass
        return {
            "algorithm": "usad",
            "model_path": result["model_path"],
            "metadata_path": result["metadata_path"],
            "scaler_path": result.get("scaler_path"),
            "feature_columns": feature_columns,
            "window_size": window_size,
            "threshold": result["threshold"],
        }

    def train_random_forest(self, df, feature_columns, timestamp_column="timestamp",
                             label_col=None, artifact_dir=None) -> dict:
        if artifact_dir is None:
            artifact_dir = os.path.join(self.artifact_dir, "random_forest")
        adapter_cls = get_model("random_forest")
        adapter = adapter_cls()
        trained = adapter.train(df, feature_columns, timestamp_column=timestamp_column,
                                label_col=label_col, artifact_dir=artifact_dir)
        return {
            "algorithm": "random_forest",
            "model_path": trained.model_path,
            "metadata_path": trained.metadata_path,
            "feature_columns": trained.feature_columns,
            "threshold": trained.threshold,
            "available": trained.metadata.get("available", False),
            "unavailable_reason": trained.metadata.get("reason", ""),
        }

    def train_lstm_forecasting(self, df, feature_columns, timestamp_column="timestamp",
                                artifact_dir=None, **kwargs) -> dict:
        if artifact_dir is None:
            artifact_dir = os.path.join(self.artifact_dir, "lstm_forecasting")
        return train_lstm_forecaster(
            df=df,
            feature_columns=feature_columns,
            timestamp_column=timestamp_column,
            artifact_dir=artifact_dir,
            **kwargs,
        )

    # ----------------------------------------------------------------- predict

    def predict_lstm(self, df, timestamp_column, model_path, scaler_path, metadata_path) -> dict:
        cache_key = f"lstm:{model_path}"
        artifacts = MLService._model_cache.get(cache_key)
        if artifacts is None:
            artifacts = load_artifacts(model_path=model_path, scaler_path=scaler_path,
                                       metadata_path=metadata_path, device="cpu")
            MLService._model_cache[cache_key] = artifacts
        result = predict_with_timing(artifacts=artifacts, df=df,
                                     timestamp_column=timestamp_column, device="cpu")
        events = [
            {"timestamp": str(e["timestamp"]), "anomaly_score": float(e["anomaly_score"]),
             "threshold": float(e["threshold"])}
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

    def predict_isolation_forest(self, df, feature_columns, model_path,
                                  timestamp_column="timestamp", contamination=0.05) -> dict:
        from ml.src.isolation_forest import load_model as load_if, predict_isolation_forest
        cache_key = f"iforest:{model_path}"
        model = MLService._model_cache.get(cache_key)
        if model is None:
            model = load_if(model_path)
            MLService._model_cache[cache_key] = model
        X = df[feature_columns].values.astype(np.float64)
        result = predict_isolation_forest(model, X)
        timestamps = df[timestamp_column].astype(str).tolist() if timestamp_column in df.columns else [str(i) for i in range(len(df))]
        events = [{"timestamp": timestamps[i], "anomaly_score": float(result.scores[i]),
                   "threshold": float(result.threshold)} for i, f in enumerate(result.flags) if f]
        return {
            "algorithm": "isolation_forest",
            "timestamps": timestamps,
            "scores": [float(s) for s in result.scores],
            "flags": [bool(f) for f in result.flags],
            "threshold": float(result.threshold),
            "n_anomalies": int(result.flags.sum()),
            "events": events,
        }

    def predict_robust_zscore(self, df, feature_columns, timestamp_column="timestamp",
                               model_path=None, threshold=None) -> dict:
        adapter_cls = get_model("robust_zscore")
        if model_path:
            adapter = adapter_cls.load(model_path)
        else:
            adapter = adapter_cls(threshold=threshold or 3.5)
        kwargs = {}
        if threshold is not None:
            kwargs["threshold"] = threshold
        if model_path:
            kwargs["model_path"] = model_path
        prediction = adapter.predict(df, feature_columns, timestamp_column=timestamp_column, **kwargs)
        return {
            "algorithm": "robust_zscore",
            "timestamps": prediction.timestamps,
            "scores": prediction.scores,
            "flags": prediction.flags,
            "threshold": prediction.threshold,
            "n_anomalies": prediction.n_anomalies,
            "inference_time_seconds": prediction.inference_time_seconds,
            "events": prediction.events,
        }

    def predict_statistical(self, df, feature_columns, method="rolling_zscore", **kwargs) -> dict:
        results = detect_statistical(df, feature_columns, method=method, **kwargs)
        n_rows = len(df)
        combined_flags = np.zeros(n_rows, dtype=bool)
        all_scores = []
        for col, stat_result in results.items():
            combined_flags |= stat_result.flags
            all_scores.append(stat_result.scores)
        row_scores = np.mean(np.stack(all_scores), axis=0) if all_scores else np.zeros(n_rows)
        timestamps = df["timestamp"].astype(str).tolist() if "timestamp" in df.columns else [str(i) for i in range(n_rows)]
        events = [{"timestamp": timestamps[i], "anomaly_score": float(row_scores[i]), "threshold": 0.0}
                  for i, f in enumerate(combined_flags) if f]
        return {
            "algorithm": method,
            "timestamps": timestamps,
            "scores": [float(s) for s in row_scores],
            "flags": [bool(f) for f in combined_flags],
            "threshold": 0.0,
            "n_anomalies": int(combined_flags.sum()),
            "events": events,
        }

    def predict_usad(self, df, feature_columns, timestamp_column="timestamp",
                     model_path=None, metadata_path=None, window_size=30) -> dict:
        if not model_path or not metadata_path:
            raise ValueError("USAD requires model_path and metadata_path.")

        import json as _json
        # Load window_size and the persisted scaler path from metadata.
        scaler_path = None
        try:
            with open(metadata_path) as _f:
                _meta = _json.load(_f)
                window_size = int(_meta.get("window_size", window_size))
                scaler_path = _meta.get("scaler_path")
        except Exception:
            pass

        X_raw = df[feature_columns].values.astype(np.float64)
        # Fill NaNs before scaling (forward-fill then back-fill)
        X_df = pd.DataFrame(X_raw, columns=feature_columns).ffill().bfill()
        X_raw = X_df.values
        if scaler_path and os.path.exists(scaler_path):
            # Reuse the scaler fitted on training data only — no leakage and
            # consistent input statistics between training and inference.
            scaler = joblib.load(scaler_path)
        else:
            # Legacy artifacts saved before the scaler was persisted: fall
            # back to fitting on the scoring window (documented limitation).
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
        full_scaled = scaler.fit_transform(X_raw) if not (
            scaler_path and os.path.exists(scaler_path)
        ) else scaler.transform(X_raw)
        full_scaled = full_scaled.astype(np.float32)

        timestamps = df[timestamp_column].values if timestamp_column in df.columns else None
        win = make_windows(full_scaled, timestamps=timestamps, window_size=window_size, stride=1)
        return predict_usad_fn(
            model_path=model_path, metadata_path=metadata_path,
            df_windows=win.windows, end_timestamps=win.end_timestamps,
        )

    def predict_random_forest(self, df, feature_columns, timestamp_column="timestamp",
                               model_path=None, metadata_path=None) -> dict:
        adapter_cls = get_model("random_forest")
        adapter = adapter_cls()
        prediction = adapter.predict(
            df, feature_columns, timestamp_column=timestamp_column,
            model_path=model_path, metadata_path=metadata_path,
        )
        available = model_path is None or (
            metadata_path and os.path.exists(metadata_path) and
            json.load(open(metadata_path)).get("available", True)
        )
        return {
            "algorithm": "random_forest",
            "timestamps": prediction.timestamps,
            "scores": prediction.scores,
            "flags": prediction.flags,
            "threshold": prediction.threshold,
            "n_anomalies": prediction.n_anomalies,
            "inference_time_seconds": prediction.inference_time_seconds,
            "events": prediction.events,
            "available": available,
        }

    def predict_lstm_forecasting(self, df, feature_columns, timestamp_column="timestamp",
                                  model_path=None, scaler_path=None, metadata_path=None,
                                  include_residual_signal=False) -> dict:
        if not model_path or not scaler_path or not metadata_path:
            raise ValueError("LSTM Forecasting requires model_path, scaler_path, and metadata_path.")
        return predict_lstm_forecaster(
            df=df,
            feature_columns=feature_columns,
            timestamp_column=timestamp_column,
            model_path=model_path,
            scaler_path=scaler_path,
            metadata_path=metadata_path,
            include_residual_anomaly_signal=include_residual_signal,
        )

    # ----------------------------------------------------------------- ensemble

    def run_ensemble_detection(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        model_artifacts: Optional[dict] = None,
        weights: Optional[dict] = None,
        train_missing: bool = True,
        artifact_dir: Optional[str] = None,
        label_col: Optional[str] = None,
        include_forecast_residual: bool = False,
    ) -> dict:
        """Run all available anomaly detection models and combine via ensemble.

        Random Forest is included only when it has been trained on labelled data.
        LSTM Forecasting is NOT included as an anomaly detector unless
        include_forecast_residual=True and its residual signal is calibrated.
        """
        if artifact_dir is None:
            artifact_dir = self.artifact_dir
        prep = preprocess_pipeline(df, feature_columns)
        timestamps = df[timestamp_column].values if timestamp_column in df.columns else None
        model_artifacts = model_artifacts or {}

        # --- Auto-load previously trained artifacts from disk ---
        # This avoids retraining models on every ensemble analysis.
        def _artifact_exists(*paths):
            return all(p and os.path.exists(p) for p in paths)

        iforest_default = os.path.join(artifact_dir, "isolation_forest.joblib")
        lstm_default_model = os.path.join(artifact_dir, "lstm_autoencoder.pt")
        lstm_default_scaler = os.path.join(artifact_dir, "scaler_ensemble.joblib")
        lstm_default_meta = os.path.join(artifact_dir, "metadata.json")
        # USAD weights have been written with a .pth suffix by train_usad while
        # older runs used .pt; accept either so warm runs reuse artifacts.
        usad_default_model = next(
            (
                os.path.join(artifact_dir, name)
                for name in ("usad_model.pth", "usad_model.pt")
                if os.path.exists(os.path.join(artifact_dir, name))
            ),
            os.path.join(artifact_dir, "usad_model.pth"),
        )
        usad_default_meta = os.path.join(artifact_dir, "usad_metadata.json")

        if not model_artifacts.get("isolation_forest") and _artifact_exists(iforest_default):
            model_artifacts["isolation_forest"] = {"model_path": iforest_default}

        if not model_artifacts.get("lstm_autoencoder") and _artifact_exists(
            lstm_default_model, lstm_default_scaler, lstm_default_meta
        ):
            model_artifacts["lstm_autoencoder"] = {
                "model_path": lstm_default_model,
                "scaler_path": lstm_default_scaler,
                "metadata_path": lstm_default_meta,
            }

        if not model_artifacts.get("usad") and _artifact_exists(usad_default_model, usad_default_meta):
            model_artifacts["usad"] = {
                "model_path": usad_default_model,
                "metadata_path": usad_default_meta,
            }

        model_predictions: dict[str, ModelPrediction] = {}
        model_results: dict[str, dict] = {}

        # --- 1. Robust Z-Score ---
        try:
            rz = model_artifacts.get("robust_zscore") or {}
            if not rz.get("model_path"):
                trained = self.train_robust_zscore(df, feature_columns, timestamp_column,
                                                    label_col=label_col, artifact_dir=artifact_dir)
                rz = {"model_path": trained["model_path"]}
            rz_result = self.predict_robust_zscore(df=df, feature_columns=feature_columns,
                                                    timestamp_column=timestamp_column, **rz)
            ts = rz_result.get("timestamps", [str(i) for i in range(len(df))])
            model_predictions["robust_zscore"] = ModelPrediction(
                algorithm="robust_zscore", timestamps=ts, scores=rz_result["scores"],
                flags=rz_result["flags"], threshold=rz_result["threshold"],
                n_anomalies=rz_result["n_anomalies"],
            )
            model_results["robust_zscore"] = {
                "n_anomalies": rz_result["n_anomalies"], "threshold": rz_result["threshold"],
                "available": True,
            }
        except Exception as exc:
            print(f"[ENSEMBLE] robust_zscore unavailable: {exc}")
            model_results["robust_zscore"] = {"available": False, "error": str(exc)}

        # --- 2. Isolation Forest ---
        try:
            iforest_art = model_artifacts.get("isolation_forest") or {}
            if not iforest_art.get("model_path"):
                trained = self.train_isolation_forest(df, feature_columns)
                iforest_art = {"model_path": trained["model_path"]}
            try:
                if_result = self.predict_isolation_forest(df=df, feature_columns=feature_columns,
                                                          timestamp_column=timestamp_column, **iforest_art)
            except Exception as exc:
                print(f"[ENSEMBLE] isolation_forest artifact unusable, retraining: {exc}")
                trained = self.train_isolation_forest(df, feature_columns)
                iforest_art = {"model_path": trained["model_path"]}
                if_result = self.predict_isolation_forest(df=df, feature_columns=feature_columns,
                                                          timestamp_column=timestamp_column, **iforest_art)
            ts = df[timestamp_column].astype(str).tolist() if timestamp_column in df.columns else [str(i) for i in range(len(df))]
            model_predictions["isolation_forest"] = ModelPrediction(
                algorithm="isolation_forest", timestamps=ts, scores=if_result["scores"],
                flags=if_result["flags"], threshold=if_result["threshold"],
                n_anomalies=if_result["n_anomalies"],
            )
            model_results["isolation_forest"] = {
                "n_anomalies": if_result["n_anomalies"], "threshold": if_result["threshold"],
                "available": True,
            }
        except Exception as exc:
            print(f"[ENSEMBLE] isolation_forest unavailable: {exc}")
            model_results["isolation_forest"] = {"available": False, "error": str(exc)}

        # --- 3. LSTM Autoencoder ---
        try:
            lstm_art = model_artifacts.get("lstm_autoencoder") or {}
            if lstm_art.get("model_path") and lstm_art.get("scaler_path") and lstm_art.get("metadata_path"):
                try:
                    lstm_result = self.predict_lstm(df=df, timestamp_column=timestamp_column, **lstm_art)
                except Exception as exc:
                    # Stale artifact (feature-schema/window mismatch): retrain
                    # instead of silently dropping the model from the ensemble.
                    print(f"[ENSEMBLE] lstm artifact unusable, retraining: {exc}")
                    lstm_result = None
            else:
                lstm_result = None
            if lstm_result is None:
                trained = self.train_lstm(df, timestamp_column, feature_columns, run_tag="ensemble")
                lstm_result = self.predict_lstm(
                    df=df, timestamp_column=timestamp_column,
                    model_path=trained["model_path"],
                    scaler_path=trained["scaler_path"],
                    metadata_path=trained["metadata_path"],
                )
            model_predictions["lstm_autoencoder"] = ModelPrediction(
                algorithm="lstm_autoencoder",
                timestamps=lstm_result["timestamps"], scores=lstm_result["scores"],
                flags=lstm_result["flags"], threshold=lstm_result["threshold"],
                n_anomalies=lstm_result["n_anomalies"],
            )
            model_results["lstm_autoencoder"] = {
                "n_anomalies": lstm_result["n_anomalies"], "threshold": lstm_result["threshold"],
                "inference_time_seconds": lstm_result.get("inference_time_seconds"),
                "available": True,
            }
        except Exception as exc:
            print(f"[ENSEMBLE] lstm_autoencoder unavailable: {exc}")
            model_results["lstm_autoencoder"] = {"available": False, "error": str(exc)}

        # --- 4. USAD ---
        try:
            usad_art = model_artifacts.get("usad") or {}
            if usad_art.get("model_path") and usad_art.get("metadata_path"):
                try:
                    usad_result = self.predict_usad(df=df, feature_columns=feature_columns,
                                                    timestamp_column=timestamp_column, **usad_art)
                except Exception as exc:
                    print(f"[ENSEMBLE] usad artifact unusable, retraining: {exc}")
                    usad_result = None
            else:
                usad_result = None
            if usad_result is None:
                trained = self.train_usad(df, feature_columns, timestamp_column,
                                          artifact_dir=artifact_dir)
                usad_result = self.predict_usad(
                    df=df, feature_columns=feature_columns, timestamp_column=timestamp_column,
                    model_path=trained["model_path"], metadata_path=trained["metadata_path"],
                    window_size=trained["window_size"],
                )
            model_predictions["usad"] = ModelPrediction(
                algorithm="usad",
                timestamps=usad_result["timestamps"], scores=usad_result["scores"],
                flags=usad_result["flags"], threshold=usad_result["threshold"],
                n_anomalies=usad_result["n_anomalies"],
            )
            model_results["usad"] = {
                "n_anomalies": usad_result["n_anomalies"], "threshold": usad_result["threshold"],
                "available": True,
            }
        except Exception as exc:
            print(f"[ENSEMBLE] usad unavailable: {exc}")
            model_results["usad"] = {"available": False, "error": str(exc)}

        # --- 5. Random Forest (only if labelled data exists) ---
        try:
            rf_art = model_artifacts.get("random_forest") or {}
            rf_meta_path = rf_art.get("metadata_path")
            rf_available = True
            if rf_art.get("model_path") and rf_meta_path:
                rf_result = self.predict_random_forest(
                    df=df, feature_columns=feature_columns, timestamp_column=timestamp_column,
                    model_path=rf_art["model_path"], metadata_path=rf_meta_path,
                )
                rf_available = rf_result.get("available", True)
            else:
                trained = self.train_random_forest(
                    df=df, feature_columns=feature_columns, timestamp_column=timestamp_column,
                    label_col=label_col, artifact_dir=os.path.join(artifact_dir, "random_forest"),
                )
                rf_available = trained.get("available", False)
                if rf_available:
                    rf_result = self.predict_random_forest(
                        df=df, feature_columns=feature_columns, timestamp_column=timestamp_column,
                        model_path=trained["model_path"], metadata_path=trained["metadata_path"],
                    )
                else:
                    rf_result = None

            if rf_available and rf_result:
                ts = rf_result.get("timestamps", [str(i) for i in range(len(df))])
                model_predictions["random_forest"] = ModelPrediction(
                    algorithm="random_forest", timestamps=ts,
                    scores=rf_result["scores"], flags=rf_result["flags"],
                    threshold=rf_result["threshold"], n_anomalies=rf_result["n_anomalies"],
                )
                model_results["random_forest"] = {
                    "n_anomalies": rf_result["n_anomalies"], "threshold": rf_result["threshold"],
                    "available": True,
                }
            else:
                model_results["random_forest"] = {
                    "available": False,
                    "reason": trained.get("unavailable_reason", RandomForestAdapter.UNAVAILABLE_REASON)
                    if not rf_available else "RF unavailable",
                }
        except Exception as exc:
            print(f"[ENSEMBLE] random_forest unavailable: {exc}")
            model_results["random_forest"] = {"available": False, "error": str(exc)}

        if not model_predictions:
            raise ValueError("No models available for ensemble detection.")

        # --- Ensemble combining ---
        engine = EnsembleEngine(weights=weights or DEFAULT_WEIGHTS)

        # Calibrate the ensemble threshold on the earliest portion of the
        # series (the same period used for model training), treated as the
        # normal reference period. This keeps the decision threshold tied to
        # observed score distributions instead of the arbitrary 0.5 default
        # and reduces false positives on unseen data.
        try:
            calib_frac = 0.6
            calib_preds: dict[str, ModelPrediction] = {}
            for alg, pred in model_predictions.items():
                k = max(1, int(len(pred.timestamps) * calib_frac))
                calib_preds[alg] = ModelPrediction(
                    algorithm=pred.algorithm,
                    timestamps=pred.timestamps[:k],
                    scores=pred.scores[:k],
                    flags=pred.flags[:k],
                    threshold=pred.threshold,
                    n_anomalies=int(np.sum(pred.flags[:k])),
                )
            thr, thr_method = engine.fit_threshold(calib_preds, percentile=95.0)
            print(f"[ENSEMBLE] threshold calibrated: {thr:.4f} ({thr_method})")
        except Exception as exc:
            engine.threshold = 0.5
            print(f"[ENSEMBLE] threshold calibration failed, using 0.5: {exc}")

        ensemble_result = engine.predict(model_predictions)

        # --- Anomaly assessment ---
        responsible = {
            i: [alg for alg, pred in ensemble_result.model_predictions.items()
                if i < len(pred.flags) and pred.flags[i]]
            for i in range(len(ensemble_result.timestamps))
        }
        assess_engine = AnomalyAssessmentEngine()
        offset = len(df) - len(ensemble_result.timestamps)
        df_assess = df.iloc[offset:].reset_index(drop=True)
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
                    "scores": pred.scores, "flags": pred.flags,
                    "threshold": pred.threshold, "n_anomalies": pred.n_anomalies,
                }
                for alg, pred in ensemble_result.model_predictions.items()
            },
            "model_results": model_results,
            "assessments": [
                {
                    "timestamp": a.timestamp, "sensor": a.sensor, "sensor_value": a.sensor_value,
                    "ensemble_score": a.ensemble_score, "model_agreement": a.model_agreement,
                    "category": a.category, "severity": a.severity, "confidence": a.confidence,
                    "responsible_models": a.responsible_models, "explanation": a.explanation,
                    "is_sensor_fault": a.is_sensor_fault,
                }
                for a in assessments
            ],
        }

    # ----------------------------------------------------------------- evaluate

    def evaluate(self, flags, labels, n_days=None, inference_time_seconds=None) -> dict:
        labels_arr = np.asarray(labels, dtype=int)
        result = compute_metrics_from_scores(
            scores=np.asarray(flags, dtype=float),
            labels=labels_arr, threshold=0.0, n_days=n_days,
            inference_time_seconds=inference_time_seconds,
        )
        return format_results(result)

    @staticmethod
    def _severity(score: float, threshold: float) -> str:
        if threshold <= 0:
            return "WARNING"
        if score > threshold * 2:
            return "CRITICAL"
        if score > threshold * 1.5:
            return "WARNING"
        return "WARNING"
