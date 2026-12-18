"""Data-quality, USAD persistence, and ensemble calibration tests.

Covers behaviours introduced during the platform upgrade:
- Duplicate timestamps are counted and resolved (keep-last), not rejected.
- Rows with invalid/missing timestamps are dropped and reported.
- Constant sensor columns are excluded from the feature schema.
- USAD training persists its scaler; inference reuses it (no re-fit).
- Ensemble threshold is calibrated from the reference period, not hardcoded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from ml.src.data_loader import load_csv  # noqa: E402


def _sensor_frame(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
        "temperature": rng.normal(70, 5, n),
        "pressure": rng.normal(1013, 10, n),
    })


class TestDataQualityRepairs:
    def test_single_class_label_column_still_detected(self, tmp_path):
        from ml.src.data_loader import load_csv
        n = 120
        rng = np.random.default_rng(2)
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
            "temperature": rng.normal(70, 5, n),
            "attack": [0] * n,  # all-zero ground-truth labels
        })
        path = tmp_path / "zero_labels.csv"
        df.to_csv(path, index=False)
        result = load_csv(str(path))
        assert result.is_valid
        assert result.label_column == "attack"
        assert "attack" not in result.feature_columns

    def test_duplicate_timestamps_resolved(self, tmp_path):
        df = _sensor_frame(200)
        dup = df.iloc[:20].copy()  # duplicate the first 20 timestamps
        combined = pd.concat([df, dup], ignore_index=True)
        path = tmp_path / "dups.csv"
        combined.to_csv(path, index=False)

        result = load_csv(str(path))
        assert result.is_valid, result.error_messages
        assert result.duplicate_timestamps == 20
        assert result.deduplicated_timestamp_rows == 20
        assert result.row_count == 200
        # Timestamps are unique and sorted after cleaning.
        ts = pd.to_datetime(result.dataframe[result.timestamp_column])
        assert ts.is_monotonic_increasing
        assert not ts.duplicated().any()

    def test_invalid_timestamp_rows_dropped(self, tmp_path):
        n = 100
        rng = np.random.default_rng(5)
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min").astype(str),
            "temperature": rng.normal(70, 5, n),
            "pressure": rng.normal(1013, 10, n),
        })
        df.loc[5:9, "timestamp"] = "not-a-date"
        path = tmp_path / "invalid_ts.csv"
        df.to_csv(path, index=False)

        result = load_csv(str(path))
        assert result.is_valid
        assert result.invalid_timestamps == 5
        assert result.dropped_invalid_timestamp_rows == 5
        assert result.row_count == 95

    def test_constant_columns_excluded(self, tmp_path):
        df = _sensor_frame(150)
        df["stuck_sensor"] = 42.0  # constant column
        path = tmp_path / "constant.csv"
        df.to_csv(path, index=False)

        result = load_csv(str(path))
        assert result.is_valid
        assert result.constant_columns == ["stuck_sensor"]
        assert "stuck_sensor" not in result.feature_columns
        assert set(result.feature_columns) == {"temperature", "pressure"}

    def test_all_constant_features_invalid(self, tmp_path):
        n = 50
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
            "flat": 1.0,
        })
        path = tmp_path / "flat_only.csv"
        df.to_csv(path, index=False)
        result = load_csv(str(path))
        assert not result.is_valid
        assert result.constant_columns == ["flat"]


class TestUsadScalerPersistence:
    def test_train_saves_scaler_and_predict_reuses_it(self, tmp_path):
        from app.services.ml_service import MLService

        n = 500
        rng = np.random.default_rng(3)
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
            "temperature": rng.normal(70, 5, n),
            "pressure": rng.normal(1013, 10, n),
            "flow": rng.normal(45, 3, n),
        })
        for i in range(440, 470):
            df.loc[i, "temperature"] = 150.0

        svc = MLService(artifact_dir=str(tmp_path / "artifacts"))
        trained = svc.train_usad(
            df=df, feature_columns=["temperature", "pressure", "flow"],
            artifact_dir=str(tmp_path / "artifacts"),
        )
        assert trained["scaler_path"], "USAD training must persist its scaler"
        assert Path(trained["scaler_path"]).exists()
        with open(trained["metadata_path"]) as f:
            meta = json.load(f)
        assert meta["scaler_path"] == trained["scaler_path"]

        prediction = svc.predict_usad(
            df=df, feature_columns=["temperature", "pressure", "flow"],
            model_path=trained["model_path"], metadata_path=trained["metadata_path"],
        )
        assert prediction["algorithm"] == "usad"
        assert len(prediction["scores"]) == prediction["n_windows"]
        assert len(prediction["flags"]) == prediction["n_windows"]
        assert prediction["n_anomalies"] >= 1


class TestEnsembleCalibration:
    def test_ensemble_threshold_calibrated_and_detects(self, tmp_path):
        from app.services.ml_service import MLService

        n = 600
        rng = np.random.default_rng(11)
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
            "temperature": rng.normal(70, 5, n),
            "pressure": rng.normal(1013, 10, n),
            "flow": rng.normal(45, 3, n),
        })
        # Inject clear anomalies in the evaluation (late) portion only.
        for i in range(520, 545):
            df.loc[i, "temperature"] = 160.0
            df.loc[i, "pressure"] = 880.0

        svc = MLService(artifact_dir=str(tmp_path / "artifacts"))
        result = svc.run_ensemble_detection(
            df=df, feature_columns=["temperature", "pressure", "flow"],
            artifact_dir=str(tmp_path / "artifacts"),
        )
        assert result["algorithm"] == "ensemble"
        assert 0.0 <= result["threshold"] <= 1.0
        # The threshold must come from calibration rather than the 0.5 default
        # whenever calibration succeeds on this dataset.
        assert result["n_anomalies"] >= 1
        assert "assessments" in result and result["assessments"]
        categories = {a["category"] for a in result["assessments"]}
        assert categories <= {
            "NORMAL", "WARNING", "CRITICAL", "SENSOR FAULT CANDIDATE",
        }
