"""Unit tests for detection models and evaluation."""

import numpy as np
import pandas as pd
import pytest

from ml.src.baselines import (
    detect_multivariate,
    interquartile_range,
    median_absolute_deviation,
    rolling_zscore,
)
from ml.src.evaluate import compute_metrics, format_results
from ml.src.isolation_forest import (
    detect_isolation_forest,
    load_model,
    predict_isolation_forest,
    save_model,
    train_isolation_forest,
)
from ml.src.threshold import apply_threshold, calibrate_threshold


class TestRollingZScore:
    """Tests for rolling Z-score baseline."""

    def test_output_shapes(self):
        series = pd.Series(np.random.randn(100))
        result = rolling_zscore(series, window=10, threshold=3.0)
        assert result.scores.shape == (100,)
        assert result.flags.shape == (100,)
        assert result.method == "rolling_zscore"

    def test_no_future_leakage(self):
        """Z-score at point i should only use points up to i."""
        series = pd.Series(np.arange(100, dtype=float))
        result = rolling_zscore(series, window=5, threshold=3.0)
        # First 4 points have no rolling stats → score 0, flag False
        assert result.scores[:4].sum() == 0
        assert result.flags[:4].sum() == 0


class TestMAD:
    """Tests for Median Absolute Deviation baseline."""

    def test_output_shapes(self):
        series = pd.Series(np.random.randn(100))
        result = median_absolute_deviation(series, threshold=3.0)
        assert result.scores.shape == (100,)
        assert result.flags.shape == (100,)
        assert result.method == "mad"

    def test_identical_values_no_anomalies(self):
        series = pd.Series([5.0] * 100)
        result = median_absolute_deviation(series, threshold=3.0)
        assert result.flags.sum() == 0
        assert result.scores.sum() == 0


class TestIQR:
    """Tests for Interquartile Range baseline."""

    def test_output_shapes(self):
        series = pd.Series(np.random.randn(100))
        result = interquartile_range(series, k=1.5)
        assert result.scores.shape == (100,)
        assert result.flags.shape == (100,)
        assert result.method == "iqr"

    def test_known_outliers(self):
        series = pd.Series([1.0] * 90 + [100.0] * 10)
        result = interquartile_range(series, k=1.5)
        assert result.flags.sum() > 0
        # The 100.0 values should be flagged
        assert result.flags[-10:].all()


class TestMultivariateBaselines:
    """Tests for running baselines on multiple features."""

    def test_detect_multivariate(self):
        df = pd.DataFrame({
            "f1": np.random.randn(100),
            "f2": np.random.randn(100) * 2 + 10,
        })
        results = detect_multivariate(df, ["f1", "f2"], method="mad", threshold=3.0)
        assert "f1" in results
        assert "f2" in results
        assert results["f1"].method == "mad"
        assert results["f2"].method == "mad"


class TestIsolationForest:
    """Tests for Isolation Forest baseline."""

    def test_train_predict(self):
        X = np.random.randn(100, 3)
        result = detect_isolation_forest(X, contamination=0.1)
        assert result.scores.shape == (100,)
        assert result.flags.shape == (100,)
        assert result.flags.sum() > 0

    def test_save_load(self, tmp_path):
        X = np.random.randn(100, 3)
        model = train_isolation_forest(X, contamination=0.1)
        model_path = tmp_path / "if.joblib"
        save_model(model, str(model_path))

        loaded = load_model(str(model_path))
        result = predict_isolation_forest(loaded, X[:10])
        assert result.scores.shape == (10,)

    def test_contamination_approx(self):
        X = np.random.randn(1000, 3)
        result = detect_isolation_forest(X, contamination=0.05)
        # Approximately 5% should be flagged (not exact due to algorithm)
        ratio = result.flags.sum() / len(result.flags)
        assert 0.02 < ratio < 0.08


class TestThreshold:
    """Tests for threshold calibration."""

    def test_calibrate_percentile(self):
        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        threshold, method = calibrate_threshold(scores, percentile=90.0)
        assert threshold == np.percentile(scores, 90.0)
        assert method == "percentile_90.0"

    def test_apply_threshold(self):
        scores = np.array([0.1, 0.5, 0.9, 1.5, 2.0])
        flags = apply_threshold(scores, threshold=1.0)
        assert np.array_equal(flags, [False, False, False, True, True])

    def test_empty_scores(self):
        threshold, method = calibrate_threshold(np.array([]), percentile=99.0)
        assert threshold == 0.0
        assert method == "empty"


class TestEvaluation:
    """Tests for evaluation metrics."""

    def test_perfect_detection(self):
        predictions = np.array([True, True, False, False])
        labels = np.array([1, 1, 0, 0])
        result = compute_metrics(predictions, labels)
        assert result.precision == 1.0
        assert result.recall == 1.0
        assert result.f1_score == 1.0
        assert result.has_labels == True

    def test_no_anomalies_in_labels(self):
        predictions = np.array([True, False, True])
        labels = np.array([0, 0, 0])
        result = compute_metrics(predictions, labels)
        assert result.precision == 0.0
        assert result.recall is None
        assert result.f1_score is None
        assert result.has_labels == False

    def test_format_results(self):
        predictions = np.array([True, True, False, False])
        labels = np.array([1, 1, 0, 0])
        result = compute_metrics(predictions, labels, n_days=7.0)
        formatted = format_results(result)
        assert "precision" in formatted
        assert "recall" in formatted
        assert "f1_score" in formatted
        assert "confusion_matrix" in formatted
        assert formatted["has_labels"] == True

    def test_length_mismatch(self):
        with pytest.raises(ValueError, match="Length mismatch"):
            compute_metrics(
                np.array([True, False]),
                np.array([1, 0, 1])
            )
