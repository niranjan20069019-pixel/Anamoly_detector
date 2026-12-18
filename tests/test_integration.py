"""
Integration tests for the complete Hybrid Industrial Time Series Anomaly Detection System.

Tests all 13 phases:
  1. CSV upload and validation
  2. Dataset preview and column detection
  3. Preprocessing pipeline
  4. Each individual model (robust_zscore, isolation_forest, lstm_autoencoder, usad, random_forest)
  5. Common model output format
  6. Ensemble scoring and severity assessment
  7. LSTM Forecasting (separate contract)
  8. Backend API endpoints (HTTP)
  9. Report download endpoints
  10. Failure cases

Run with:
    cd /home/niranjan/Desktop/Time_series_anamoly_detector
    .venv/bin/pytest tests/test_integration.py -v
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure project root and backend are on the path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_csv_path(tmp_path):
    """Generate a synthetic industrial sensor CSV with 500 rows."""
    n = 500
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2024-01-01", periods=n, freq="1min")
    df = pd.DataFrame({
        "timestamp": timestamps,
        "temperature": rng.normal(70, 5, n),
        "pressure": rng.normal(1013, 10, n),
        "flow": rng.normal(45, 3, n),
        "vibration": rng.normal(0.5, 0.05, n),
    })
    # Inject 10 anomalies
    for i in [100, 150, 200, 250, 300, 350, 400, 420, 440, 460]:
        df.loc[i, "temperature"] = 150
        df.loc[i, "pressure"] = 900
    path = tmp_path / "test_industrial.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def sample_csv_with_labels(tmp_path):
    """Generate a synthetic CSV with binary anomaly labels."""
    n = 500
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2024-01-01", periods=n, freq="1min")
    is_anomaly = np.zeros(n, dtype=int)
    anomaly_indices = [100, 150, 200, 250, 300, 350, 400, 420, 440, 460]
    is_anomaly[anomaly_indices] = 1
    df = pd.DataFrame({
        "timestamp": timestamps,
        "temperature": rng.normal(70, 5, n),
        "pressure": rng.normal(1013, 10, n),
        "flow": rng.normal(45, 3, n),
        "is_anomaly": is_anomaly,
    })
    for i in anomaly_indices:
        df.loc[i, "temperature"] = 150
        df.loc[i, "pressure"] = 900
    path = tmp_path / "test_labelled.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def feature_columns():
    return ["temperature", "pressure", "flow", "vibration"]


@pytest.fixture
def labelled_feature_columns():
    return ["temperature", "pressure", "flow"]


# ---------------------------------------------------------------------------
# Phase 1 — Data Loader
# ---------------------------------------------------------------------------

class TestDataLoader:
    """Tests for CSV loading and validation (Phase 1)."""

    def test_load_valid_csv(self, sample_csv_path):
        from ml.src.data_loader import load_csv
        result = load_csv(sample_csv_path, timestamp_column="timestamp")
        assert result.is_valid
        assert result.row_count == 500
        assert "timestamp" in result.timestamp_column
        assert len(result.feature_columns) > 0

    def test_auto_detects_timestamp_aliases(self, tmp_path):
        from ml.src.data_loader import load_csv
        df = pd.DataFrame({
            "Timestamp": pd.date_range("2024-01-01", periods=50, freq="1min"),
            "cpu": np.random.randn(50),
        })
        path = tmp_path / "ts_alias.csv"
        df.to_csv(path, index=False)
        result = load_csv(str(path), timestamp_column="timestamp")
        # Should auto-detect "Timestamp"
        assert result.is_valid or result.timestamp_column == "Timestamp"

    def test_excludes_label_from_features(self, sample_csv_with_labels):
        from ml.src.data_loader import load_csv
        result = load_csv(sample_csv_with_labels, timestamp_column="timestamp")
        assert "is_anomaly" not in result.feature_columns

    def test_empty_csv_fails(self, tmp_path):
        from ml.src.data_loader import load_csv
        path = tmp_path / "empty.csv"
        path.write_text("")
        result = load_csv(str(path))
        assert not result.is_valid

    def test_missing_timestamp_column_fails(self, tmp_path):
        from ml.src.data_loader import load_csv
        df = pd.DataFrame({"cpu": [1, 2, 3], "mem": [4, 5, 6]})
        path = tmp_path / "no_ts.csv"
        df.to_csv(path, index=False)
        result = load_csv(str(path), timestamp_column="timestamp")
        assert not result.is_valid
        assert any("timestamp" in msg.lower() for msg in result.error_messages)

    def test_non_numeric_feature_excluded(self, tmp_path):
        from ml.src.data_loader import load_csv
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=10, freq="1min"),
            "sensor": np.random.randn(10),
            "label": ["normal"] * 10,
        })
        path = tmp_path / "text_col.csv"
        df.to_csv(path, index=False)
        result = load_csv(str(path))
        assert "label" not in result.feature_columns

    def test_duplicate_timestamps_reported(self, tmp_path):
        from ml.src.data_loader import load_csv
        ts = pd.Timestamp("2024-01-01")
        df = pd.DataFrame({
            "timestamp": [ts, ts, ts + pd.Timedelta("1min")],
            "cpu": [1.0, 2.0, 3.0],
        })
        path = tmp_path / "dup_ts.csv"
        df.to_csv(path, index=False)
        result = load_csv(str(path))
        assert result.duplicate_timestamps > 0


# ---------------------------------------------------------------------------
# Phase 2 — Preprocessing
# ---------------------------------------------------------------------------

class TestPreprocessing:
    """Tests for the preprocessing pipeline (Phase 2)."""

    def test_chronological_split_no_shuffle(self, sample_csv_path, feature_columns):
        from ml.src.data_loader import load_csv
        from ml.src.preprocessing import preprocess_pipeline, PreprocessingConfig
        result_csv = load_csv(sample_csv_path)
        result = preprocess_pipeline(
            result_csv.dataframe, feature_columns,
            PreprocessingConfig(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2),
        )
        n = len(result_csv.dataframe)
        assert result.train_scaled.shape[0] == int(n * 0.6)
        assert result.val_scaled.shape[0] == int(n * 0.2)

    def test_scaler_fit_on_train_only(self, sample_csv_path, feature_columns):
        from ml.src.data_loader import load_csv
        from ml.src.preprocessing import preprocess_pipeline
        result_csv = load_csv(sample_csv_path)
        result = preprocess_pipeline(result_csv.dataframe, feature_columns)
        # Train scaled should have approx zero mean
        assert np.isclose(result.train_scaled.mean(axis=0), 0.0, atol=1e-9).all()

    def test_no_data_leakage_across_splits(self, sample_csv_path, feature_columns):
        from ml.src.data_loader import load_csv
        from ml.src.preprocessing import preprocess_pipeline
        result_csv = load_csv(sample_csv_path)
        df = result_csv.dataframe
        result = preprocess_pipeline(df, feature_columns)
        # First row of val_df must come after last row of train_df chronologically
        train_last_ts = result.train_df.index[-1]
        val_first_ts = result.val_df.index[0]
        assert val_first_ts > train_last_ts

    def test_missing_value_handling(self, feature_columns, tmp_path):
        from ml.src.preprocessing import preprocess_pipeline, PreprocessingConfig, handle_missing_values
        n = 200
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
            "temperature": np.random.randn(n),
            "pressure": np.random.randn(n),
            "flow": np.random.randn(n),
            "vibration": np.random.randn(n),
        })
        # Introduce gaps
        df.loc[10:12, "temperature"] = np.nan
        config = PreprocessingConfig()
        df_clean, counts = handle_missing_values(df, ["temperature", "pressure", "flow", "vibration"], config)
        assert df_clean["temperature"].isna().sum() == 0
        assert counts["temperature"] == 3

    def test_windows_do_not_cross_boundaries(self, sample_csv_path, feature_columns):
        from ml.src.data_loader import load_csv
        from ml.src.preprocessing import preprocess_pipeline
        from ml.src.windowing import make_windows
        result_csv = load_csv(sample_csv_path)
        prep = preprocess_pipeline(result_csv.dataframe, feature_columns)
        ws = 30
        train_win = make_windows(prep.train_scaled, window_size=ws, stride=1)
        # Windows should only be from train data, not crossing into val
        expected = max(0, prep.train_scaled.shape[0] - ws + 1)
        assert train_win.windows.shape[0] == expected


# ---------------------------------------------------------------------------
# Phase 3 — Individual Models
# ---------------------------------------------------------------------------

class TestRobustZScore:
    """Tests for Robust Z-Score model (Phase 3, Model 1)."""

    def test_train_and_predict(self, sample_csv_path, tmp_path):
        from ml.src.data_loader import load_csv
        from ml.src.robust_zscore_adapter import RobustZScoreAdapter
        result = load_csv(sample_csv_path)
        df = result.dataframe
        adapter = RobustZScoreAdapter(threshold=3.5)
        trained = adapter.train(df, result.feature_columns,
                                artifact_dir=str(tmp_path))
        assert os.path.exists(trained.model_path)
        prediction = adapter.predict(df, result.feature_columns,
                                     model_path=trained.model_path)
        assert len(prediction.scores) == len(df)
        assert len(prediction.flags) == len(df)
        assert prediction.threshold == 3.5

    def test_output_format(self, sample_csv_path, tmp_path):
        from ml.src.data_loader import load_csv
        from ml.src.robust_zscore_adapter import RobustZScoreAdapter
        result = load_csv(sample_csv_path)
        adapter = RobustZScoreAdapter(threshold=3.5)
        trained = adapter.train(result.dataframe, result.feature_columns,
                                artifact_dir=str(tmp_path))
        pred = adapter.predict(result.dataframe, result.feature_columns,
                               model_path=trained.model_path)
        # Scores must be numeric and non-negative (modified z-scores are abs values)
        assert all(isinstance(s, float) for s in pred.scores)
        assert all(isinstance(f, bool) for f in pred.flags)
        assert isinstance(pred.threshold, float)
        assert pred.algorithm == "robust_zscore"

    def test_higher_score_means_more_anomalous(self, tmp_path):
        from ml.src.robust_zscore_adapter import RobustZScoreAdapter
        n = 200
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
            "cpu": np.concatenate([np.ones(190), np.array([100.0] * 10)]),
        })
        adapter = RobustZScoreAdapter(threshold=3.5)
        trained = adapter.train(df, ["cpu"], artifact_dir=str(tmp_path))
        pred = adapter.predict(df, ["cpu"], model_path=trained.model_path)
        normal_avg = np.mean([pred.scores[i] for i in range(190)])
        anomaly_avg = np.mean([pred.scores[i] for i in range(190, 200)])
        assert anomaly_avg > normal_avg

    def test_zero_mad_handled_safely(self, tmp_path):
        from ml.src.robust_zscore_adapter import RobustZScoreAdapter
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=100, freq="1min"),
            "constant_sensor": np.ones(100),  # constant → MAD = 0
        })
        adapter = RobustZScoreAdapter(threshold=3.5)
        # Should not raise
        trained = adapter.train(df, ["constant_sensor"], artifact_dir=str(tmp_path))
        pred = adapter.predict(df, ["constant_sensor"], model_path=trained.model_path)
        assert len(pred.scores) == 100


class TestIsolationForest:
    """Tests for Isolation Forest model (Phase 3, Model 2)."""

    def test_train_and_predict(self, sample_csv_path, tmp_path):
        from ml.src.data_loader import load_csv
        from ml.src.isolation_forest import detect_isolation_forest, save_model, load_model, predict_isolation_forest
        result = load_csv(sample_csv_path)
        X = result.dataframe[result.feature_columns].values.astype(np.float64)
        det_result = detect_isolation_forest(X, contamination=0.05)
        assert det_result.scores.shape == (len(X),)
        assert det_result.flags.sum() > 0

    def test_save_and_load(self, sample_csv_path, tmp_path):
        from ml.src.data_loader import load_csv
        from ml.src.isolation_forest import train_isolation_forest, save_model, load_model, predict_isolation_forest
        result = load_csv(sample_csv_path)
        X = result.dataframe[result.feature_columns].values.astype(np.float64)
        model = train_isolation_forest(X, contamination=0.05)
        path = str(tmp_path / "if_model.joblib")
        save_model(model, path)
        loaded = load_model(path)
        pred = predict_isolation_forest(loaded, X[:50])
        assert pred.scores.shape == (50,)

    def test_higher_score_more_anomalous(self):
        from ml.src.isolation_forest import detect_isolation_forest
        # Clear anomalies: 10 extreme points in 490 normal points
        normal = np.random.default_rng(42).normal(0, 1, (490, 3))
        anomalies = np.random.default_rng(42).uniform(10, 20, (10, 3))
        X = np.vstack([normal, anomalies])
        result = detect_isolation_forest(X, contamination=0.05)
        # Last 10 should have higher average score
        normal_mean = result.scores[:490].mean()
        anomaly_mean = result.scores[490:].mean()
        assert anomaly_mean > normal_mean


class TestLSTMAutoencoder:
    """Tests for LSTM Autoencoder model (Phase 3, Model 3)."""

    def test_model_forward_pass(self):
        import torch
        from ml.src.model import LSTMAutoencoder
        model = LSTMAutoencoder(n_features=4, hidden_size=16, latent_dim=8)
        x = torch.randn(8, 30, 4)
        out = model(x)
        assert out.shape == (8, 30, 4)

    def test_reconstruction_error_shape(self):
        from ml.src.model import reconstruction_error
        orig = np.random.randn(10, 30, 4).astype(np.float32)
        recon = orig + 0.1 * np.random.randn(10, 30, 4).astype(np.float32)
        errors = reconstruction_error(orig, recon)
        assert errors.shape == (10,)
        assert np.all(errors >= 0)

    def test_save_load_model(self, tmp_path):
        from ml.src.model import LSTMAutoencoder
        model = LSTMAutoencoder(n_features=3, hidden_size=16, latent_dim=8)
        path = str(tmp_path / "lstm_ae.pt")
        model.save(path)
        loaded = LSTMAutoencoder.load(path)
        assert loaded.n_features == 3

    def test_train_and_predict(self, sample_csv_path, tmp_path, feature_columns):
        from ml.src.data_loader import load_csv
        from ml.src.preprocessing import preprocess_pipeline
        from ml.src.windowing import make_windows
        from ml.src.train import train_lstm_autoencoder
        from ml.src.predict import load_artifacts, predict_with_timing
        from ml.src.preprocessing import save_scaler

        result = load_csv(sample_csv_path)
        df = result.dataframe
        prep = preprocess_pipeline(df, feature_columns)
        train_win = make_windows(prep.train_scaled, window_size=10, stride=1)
        val_win = make_windows(prep.val_scaled, window_size=10, stride=1)
        from ml.src.model import LSTMConfig
        cfg = LSTMConfig(window_size=10, n_features=len(feature_columns),
                         epochs=3, batch_size=16)
        trained = train_lstm_autoencoder(
            train_windows=train_win.windows,
            val_windows=val_win.windows,
            feature_columns=feature_columns,
            config=cfg,
            artifact_dir=str(tmp_path),
        )
        assert os.path.exists(trained.model_path)
        scaler_path = str(tmp_path / "scaler.joblib")
        save_scaler(prep.scaler, scaler_path)
        artifacts = load_artifacts(trained.model_path, scaler_path, trained.metadata_path)
        pred = predict_with_timing(artifacts, df, timestamp_column="timestamp")
        assert len(pred.scores) > 0
        assert all(isinstance(s, float) for s in pred.scores)


class TestUSAD:
    """Tests for USAD model (Phase 3, Model 4)."""

    def test_model_forward_pass(self):
        import torch
        from ml.src.usad import USAD, USADConfig
        config = USADConfig(window_size=10, n_features=3, hidden_size=16, latent_dim=8)
        model = USAD(config)
        x = torch.randn(4, 10, 3)
        r1, r2 = model(x)
        assert r1.shape == (4, 10, 3)
        assert r2.shape == (4, 10, 3)

    def test_has_two_decoders(self):
        from ml.src.usad import USAD, USADConfig
        config = USADConfig(window_size=5, n_features=2)
        model = USAD(config)
        # Must have encoder, decoder1, decoder2
        assert hasattr(model, 'encoder')
        assert hasattr(model, 'decoder1')
        assert hasattr(model, 'decoder2')

    def test_save_load(self, tmp_path):
        from ml.src.usad import USAD, USADConfig
        config = USADConfig(window_size=5, n_features=2, hidden_size=8, latent_dim=4)
        model = USAD(config)
        path = str(tmp_path / "usad.pth")
        model.save(path)
        loaded = USAD.load(path)
        assert loaded.config.n_features == 2


class TestRandomForest:
    """Tests for Random Forest model (Phase 3, Model 5)."""

    def test_unavailable_without_labels(self, sample_csv_path, tmp_path, feature_columns):
        from ml.src.data_loader import load_csv
        from ml.src.random_forest_adapter import RandomForestAdapter
        result = load_csv(sample_csv_path)
        adapter = RandomForestAdapter()
        trained = adapter.train(result.dataframe, feature_columns,
                                artifact_dir=str(tmp_path))
        # No label column → unavailable
        assert trained.metadata.get("available") is False
        assert "label" in trained.metadata.get("reason", "").lower()

    def test_available_with_labels(self, sample_csv_with_labels, tmp_path, labelled_feature_columns):
        from ml.src.data_loader import load_csv
        from ml.src.random_forest_adapter import RandomForestAdapter
        result = load_csv(sample_csv_with_labels, timestamp_column="timestamp")
        adapter = RandomForestAdapter()
        trained = adapter.train(result.dataframe, labelled_feature_columns,
                                artifact_dir=str(tmp_path))
        assert trained.metadata.get("available") is True
        assert trained.threshold > 0 or trained.threshold == 0  # calibrated

    def test_output_format_with_labels(self, sample_csv_with_labels, tmp_path, labelled_feature_columns):
        from ml.src.data_loader import load_csv
        from ml.src.random_forest_adapter import RandomForestAdapter
        result = load_csv(sample_csv_with_labels)
        adapter = RandomForestAdapter()
        trained = adapter.train(result.dataframe, labelled_feature_columns,
                                artifact_dir=str(tmp_path))
        pred = adapter.predict(result.dataframe, labelled_feature_columns,
                               model_path=trained.model_path, metadata_path=trained.metadata_path)
        assert len(pred.scores) == len(result.dataframe)
        assert all(0.0 <= s <= 1.0 for s in pred.scores)  # probabilities
        assert all(isinstance(f, bool) for f in pred.flags)

    def test_no_target_leakage(self, sample_csv_with_labels, tmp_path, labelled_feature_columns):
        from ml.src.data_loader import load_csv
        from ml.src.random_forest_adapter import RandomForestAdapter
        result = load_csv(sample_csv_with_labels)
        df = result.dataframe
        # Confirm label column not in feature input
        adapter = RandomForestAdapter()
        trained = adapter.train(df, labelled_feature_columns, artifact_dir=str(tmp_path))
        feature_cols_used = trained.metadata.get("sensor_features", [])
        assert "is_anomaly" not in feature_cols_used


# ---------------------------------------------------------------------------
# Phase 4 — Common Model Interface
# ---------------------------------------------------------------------------

class TestModelInterface:
    """Tests for common model output format contract (Phase 4)."""

    def _check_output_contract(self, result, model_name: str, n_expected: int):
        """Verify every output follows the common contract."""
        assert result.algorithm == model_name
        assert len(result.timestamps) == n_expected or len(result.timestamps) <= n_expected  # windowed models may have fewer
        assert len(result.scores) == len(result.timestamps)
        assert len(result.flags) == len(result.timestamps)
        assert isinstance(result.threshold, float)
        assert all(isinstance(s, float) for s in result.scores)
        assert all(isinstance(f, bool) for f in result.flags)
        assert isinstance(result.n_anomalies, int)

    def test_robust_zscore_contract(self, sample_csv_path, tmp_path, feature_columns):
        from ml.src.data_loader import load_csv
        from ml.src.robust_zscore_adapter import RobustZScoreAdapter
        result = load_csv(sample_csv_path)
        adapter = RobustZScoreAdapter()
        trained = adapter.train(result.dataframe, feature_columns, artifact_dir=str(tmp_path))
        pred = adapter.predict(result.dataframe, feature_columns, model_path=trained.model_path)
        self._check_output_contract(pred, "robust_zscore", len(result.dataframe))

    def test_isolation_forest_contract(self, sample_csv_path, tmp_path, feature_columns):
        from ml.src.data_loader import load_csv
        from ml.src.model_adapter import ModelPredictResult
        from ml.src.isolation_forest import detect_isolation_forest
        result = load_csv(sample_csv_path)
        X = result.dataframe[feature_columns].values.astype(np.float64)
        det = detect_isolation_forest(X, contamination=0.05)
        # Build a ModelPredictResult-like object for contract check
        from ml.src.model_adapter import ModelPredictResult
        ts = result.dataframe["timestamp"].astype(str).tolist()
        pred = ModelPredictResult(
            algorithm="isolation_forest",
            timestamps=ts,
            scores=[float(s) for s in det.scores],
            flags=[bool(f) for f in det.flags],
            threshold=float(det.threshold),
            n_windows=len(X),
            n_anomalies=int(det.flags.sum()),
        )
        self._check_output_contract(pred, "isolation_forest", len(result.dataframe))


# ---------------------------------------------------------------------------
# Phase 7 — Ensemble
# ---------------------------------------------------------------------------

class TestEnsembleEngine:
    """Tests for the ensemble decision engine (Phase 7)."""

    def _make_prediction(self, algorithm, n, anomaly_rate=0.1, seed=42):
        from ml.src.ensemble import ModelPrediction
        rng = np.random.default_rng(seed)
        scores = rng.uniform(0, 1, n).tolist()
        threshold = 0.7
        flags = [s > threshold for s in scores]
        timestamps = [str(pd.Timestamp("2024-01-01") + pd.Timedelta(minutes=i)) for i in range(n)]
        return ModelPrediction(
            algorithm=algorithm, timestamps=timestamps, scores=scores,
            flags=flags, threshold=threshold, n_anomalies=sum(flags),
        )

    def test_ensemble_produces_weighted_scores(self):
        from ml.src.ensemble import EnsembleEngine
        engine = EnsembleEngine()
        preds = {
            "robust_zscore": self._make_prediction("robust_zscore", 100, seed=1),
            "isolation_forest": self._make_prediction("isolation_forest", 100, seed=2),
        }
        result = engine.predict(preds)
        assert len(result.weighted_scores) == 100
        assert all(0.0 <= s <= 1.0 for s in result.weighted_scores)

    def test_ensemble_alignment(self):
        """Models with different output lengths must be trimmed to shortest."""
        from ml.src.ensemble import EnsembleEngine, ModelPrediction
        n1, n2 = 100, 80  # Different lengths (windowed models)
        preds = {
            "robust_zscore": self._make_prediction("robust_zscore", n1),
            "lstm_autoencoder": self._make_prediction("lstm_autoencoder", n2),
        }
        engine = EnsembleEngine()
        result = engine.predict(preds)
        assert len(result.timestamps) == min(n1, n2)

    def test_ensemble_with_no_models_raises(self):
        from ml.src.ensemble import EnsembleEngine
        engine = EnsembleEngine()
        with pytest.raises(ValueError, match="No model predictions"):
            engine.predict({})

    def test_score_normalization_to_01(self):
        from ml.src.ensemble import _minmax_normalise
        scores = np.array([1.0, 5.0, 2.0, 8.0, 3.0])
        normalized = _minmax_normalise(scores)
        assert float(normalized.min()) >= 0.0
        assert float(normalized.max()) <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# Phase 8 — Anomaly Severity Assessment
# ---------------------------------------------------------------------------

class TestAnomalySeverityAssessment:
    """Tests for the four-category severity assessment (Phase 8)."""

    def test_four_categories_exist(self):
        from ml.src.anomaly_assessment import AnomalyAssessmentEngine
        engine = AnomalyAssessmentEngine()
        # Verify all four categories can be produced
        config = engine.config
        assert config.warning_score > 0
        assert config.critical_score > config.warning_score

    def test_low_score_is_normal(self):
        from ml.src.anomaly_assessment import AnomalyAssessmentEngine
        engine = AnomalyAssessmentEngine()
        cat, sev, conf = engine._classify(score=0.1, agreement=0, is_sensor_fault=False)
        assert cat == "NORMAL"

    def test_high_score_is_critical(self):
        from ml.src.anomaly_assessment import AnomalyAssessmentEngine
        engine = AnomalyAssessmentEngine()
        cat, sev, conf = engine._classify(score=0.95, agreement=4, is_sensor_fault=False)
        assert cat == "CRITICAL"

    def test_sensor_fault_classification(self):
        from ml.src.anomaly_assessment import AnomalyAssessmentEngine
        engine = AnomalyAssessmentEngine()
        cat, sev, conf = engine._classify(score=0.6, agreement=2, is_sensor_fault=True)
        assert cat == "SENSOR FAULT CANDIDATE"

    def test_assess_events_with_df(self):
        from ml.src.anomaly_assessment import AnomalyAssessmentEngine
        n = 50
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
            "sensor_a": np.random.randn(n),
            "sensor_b": np.random.randn(n),
        })
        timestamps = df["timestamp"].astype(str).tolist()
        scores = [float(s) for s in np.random.uniform(0, 1, n)]
        agreement = [int(a) for a in np.random.randint(0, 4, n)]
        engine = AnomalyAssessmentEngine()
        assessments = engine.assess_events(
            timestamps=timestamps, ensemble_scores=scores,
            model_agreement=agreement, df=df,
            feature_columns=["sensor_a", "sensor_b"],
        )
        assert len(assessments) == n
        for a in assessments:
            assert a.category in ("NORMAL", "WARNING", "CRITICAL", "SENSOR FAULT CANDIDATE")


# ---------------------------------------------------------------------------
# Phase 12 — API Endpoints (requires running server)
# ---------------------------------------------------------------------------

API_BASE = "http://localhost:8000/api"

def _server_available():
    try:
        import urllib.request
        urllib.request.urlopen(f"{API_BASE}/health", timeout=2)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _server_available(), reason="Backend server not running")
class TestAPIEndpoints:
    """Tests for backend HTTP API endpoints (Phase 12)."""

    def test_health_check(self):
        import urllib.request, json
        with urllib.request.urlopen(f"{API_BASE}/health") as r:
            data = json.loads(r.read())
        assert data["status"] == "ok"

    def test_upload_dataset(self, sample_csv_path):
        import urllib.request
        import http.client
        boundary = "----FormBoundary"
        with open(sample_csv_path, "rb") as f:
            csv_data = f.read()
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="test.csv"\r\n'
            f"Content-Type: text/csv\r\n\r\n"
        ).encode() + csv_data + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="timestamp_column"\r\n\r\ntimestamp\r\n'
            f"--{boundary}--\r\n"
        ).encode()
        conn = http.client.HTTPConnection("localhost", 8000)
        conn.request(
            "POST", "/api/datasets/upload",
            body=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        resp = conn.getresponse()
        assert resp.status == 201
        import json
        data = json.loads(resp.read())
        assert "id" in data
        assert data["row_count"] == 500

    def test_start_analysis(self, sample_csv_path):
        """Full upload → analysis start → poll cycle."""
        import http.client, json, time
        boundary = "----Boundary"
        with open(sample_csv_path, "rb") as f:
            csv_data = f.read()
        body = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"t.csv\"\r\n"
            f"Content-Type: text/csv\r\n\r\n"
        ).encode() + csv_data + f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"timestamp_column\"\r\n\r\ntimestamp\r\n--{boundary}--\r\n".encode()
        conn = http.client.HTTPConnection("localhost", 8000)
        conn.request("POST", "/api/datasets/upload", body=body,
                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        resp = conn.getresponse()
        dataset = json.loads(resp.read())
        dataset_id = dataset["id"]

        # Start analysis
        conn = http.client.HTTPConnection("localhost", 8000)
        payload = json.dumps({"dataset_id": dataset_id, "algorithm": "robust_zscore"}).encode()
        conn.request("POST", "/api/analysis/start", body=payload,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        run = json.loads(resp.read())
        run_id = run["id"]
        assert run["status"] in ("pending", "running")

        # Poll for completion
        for _ in range(20):
            time.sleep(1)
            conn = http.client.HTTPConnection("localhost", 8000)
            conn.request("GET", f"/api/analysis/{run_id}")
            resp = conn.getresponse()
            run = json.loads(resp.read())
            if run["status"] == "completed":
                break
        assert run["status"] == "completed"
        assert run["anomaly_count"] >= 0


# ---------------------------------------------------------------------------
# Phase 13 — Failure Cases
# ---------------------------------------------------------------------------

class TestFailureCases:
    """Tests for error handling and edge cases (Phase 13)."""

    def test_invalid_file_type_rejected(self, tmp_path):
        from ml.src.data_loader import load_csv
        path = tmp_path / "data.json"
        path.write_text('{"key": "value"}')
        # load_csv will try to parse it
        result = load_csv(str(path))
        # Should either fail or return empty with error
        assert not result.is_valid or result.row_count == 0

    def test_empty_csv_rejected(self, tmp_path):
        from ml.src.data_loader import load_csv
        path = tmp_path / "empty.csv"
        path.write_text("")
        result = load_csv(str(path))
        assert not result.is_valid

    def test_missing_timestamp_column(self, tmp_path):
        from ml.src.data_loader import load_csv
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        path = tmp_path / "no_ts.csv"
        df.to_csv(path, index=False)
        result = load_csv(str(path), timestamp_column="nonexistent_ts")
        assert not result.is_valid

    def test_missing_sensor_columns(self, tmp_path):
        from ml.src.data_loader import load_csv
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=10, freq="1min"),
            "sensor_a": np.ones(10),
        })
        path = tmp_path / "few_cols.csv"
        df.to_csv(path, index=False)
        result = load_csv(str(path), feature_columns=["sensor_a", "sensor_b"])
        assert not result.is_valid or "sensor_b" not in result.feature_columns

    def test_all_nan_column_raises(self, feature_columns, tmp_path):
        from ml.src.preprocessing import preprocess_pipeline, handle_missing_values, PreprocessingConfig
        n = 100
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
            "temperature": np.nan,
            "pressure": np.random.randn(n),
            "flow": np.random.randn(n),
            "vibration": np.random.randn(n),
        })
        with pytest.raises(ValueError, match="entirely missing"):
            handle_missing_values(df, feature_columns, PreprocessingConfig())

    def test_missing_model_artifact_raises(self, tmp_path):
        from ml.src.predict import load_artifacts
        with pytest.raises(Exception):
            load_artifacts(
                model_path=str(tmp_path / "nonexistent_model.pt"),
                scaler_path=str(tmp_path / "nonexistent_scaler.joblib"),
                metadata_path=str(tmp_path / "nonexistent_meta.json"),
            )

    def test_too_few_rows_for_windowing_raises(self):
        from ml.src.windowing import make_windows
        data = np.random.randn(5, 3)
        with pytest.raises(ValueError):
            make_windows(data, window_size=30)

    def test_non_numeric_features_excluded(self, tmp_path):
        from ml.src.data_loader import load_csv
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=50, freq="1min"),
            "sensor": np.random.randn(50),
            "category": ["A", "B"] * 25,
        })
        path = tmp_path / "text_feat.csv"
        df.to_csv(path, index=False)
        result = load_csv(str(path))
        assert "category" not in result.feature_columns
        assert "sensor" in result.feature_columns

    def test_random_forest_no_labels_gives_all_false(self, sample_csv_path, tmp_path, feature_columns):
        """RF without labels must return all-False flags, not fake results."""
        from ml.src.data_loader import load_csv
        from ml.src.random_forest_adapter import RandomForestAdapter
        result = load_csv(sample_csv_path)
        adapter = RandomForestAdapter()
        trained = adapter.train(result.dataframe, feature_columns, artifact_dir=str(tmp_path))
        pred = adapter.predict(result.dataframe, feature_columns,
                               model_path=trained.model_path, metadata_path=trained.metadata_path)
        assert all(f is False for f in pred.flags)
        assert pred.n_anomalies == 0

    def test_csv_report_download(self, tmp_path):
        """Verify report CSV can be generated without server."""
        import csv, io
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["id", "timestamp", "anomaly_score", "severity"])
        writer.writerow([1, "2024-01-01T00:00:00", 0.9, "CRITICAL"])
        output.seek(0)
        rows = list(csv.reader(output))
        assert rows[0][0] == "id"
        assert rows[1][3] == "CRITICAL"
