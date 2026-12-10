"""Unit tests for the preprocessing pipeline."""

import numpy as np
import pandas as pd
import pytest

from ml.src.preprocessing import (
    PreprocessingConfig,
    chronological_split,
    fit_scaler,
    handle_missing_values,
    preprocess_pipeline,
    transform_with_scaler,
)
from ml.src.windowing import make_windows


@pytest.fixture
def sample_df():
    """Create a simple sorted DataFrame with known patterns."""
    n = 100
    timestamps = pd.date_range("2026-01-01", periods=n, freq="min")
    data = {
        "timestamp": timestamps,
        "cpu_usage": np.random.normal(50, 10, n),
        "memory_usage": np.random.normal(60, 8, n),
        "disk_io": np.random.normal(100, 15, n),
    }
    return pd.DataFrame(data)


class TestHandleMissingValues:
    """Tests for missing value handling."""

    def test_no_missing_values(self, sample_df):
        df, missing = handle_missing_values(
            sample_df, ["cpu_usage", "memory_usage", "disk_io"], PreprocessingConfig()
        )
        assert df.isna().sum().sum() == 0
        assert all(v == 0 for v in missing.values())

    def test_small_gaps_interpolated(self, sample_df):
        df = sample_df.copy()
        # Introduce a small gap (3 consecutive NaNs)
        df.loc[10:12, "cpu_usage"] = np.nan
        df_clean, _ = handle_missing_values(
            df, ["cpu_usage"], PreprocessingConfig(small_gap_threshold=5)
        )
        assert df_clean["cpu_usage"].isna().sum() == 0

    def test_all_nan_column_raises(self, sample_df):
        df = sample_df.copy()
        df["cpu_usage"] = np.nan
        with pytest.raises(ValueError, match="entirely missing"):
            handle_missing_values(df, ["cpu_usage"], PreprocessingConfig())


class TestChronologicalSplit:
    """Tests for chronological train/val/test split."""

    def test_split_ratios(self, sample_df):
        train, val, test, ts, vs, te = chronological_split(
            sample_df,
            PreprocessingConfig(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2),
        )
        n = len(sample_df)
        assert len(train) == int(n * 0.6)
        assert len(val) == int(n * 0.2)
        assert len(test) == n - int(n * 0.6) - int(n * 0.2)
        assert len(train) + len(val) + len(test) == n

    def test_no_shuffling(self, sample_df):
        train, _, _, _, _, _ = chronological_split(
            sample_df,
            PreprocessingConfig(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25),
        )
        # Train should contain the first half of timestamps
        assert train["timestamp"].iloc[0] == sample_df["timestamp"].iloc[0]
        assert train["timestamp"].iloc[-1] <= sample_df["timestamp"].iloc[len(train) - 1]

    def test_invalid_ratios_raise(self, sample_df):
        with pytest.raises(ValueError, match="sum to 1.0"):
            chronological_split(
                sample_df,
                PreprocessingConfig(train_ratio=0.5, val_ratio=0.3, test_ratio=0.3),
            )


class TestScaler:
    """Tests for StandardScaler fit/transform."""

    def test_scaler_fit_train_only(self, sample_df):
        train_df = sample_df.iloc[:60]
        scaler = fit_scaler(train_df, ["cpu_usage", "memory_usage", "disk_io"])
        assert scaler.mean_.shape == (3,)
        assert scaler.scale_.shape == (3,)

    def test_transform_zero_mean_unit_variance(self, sample_df):
        train_df = sample_df.iloc[:60]
        scaler = fit_scaler(train_df, ["cpu_usage"])
        train_scaled = transform_with_scaler(scaler, train_df, ["cpu_usage"])
        assert np.isclose(train_scaled.mean(), 0.0, atol=1e-10)
        assert np.isclose(train_scaled.std(), 1.0, atol=1e-10)

    def test_save_load_scaler(self, sample_df, tmp_path):
        train_df = sample_df.iloc[:60]
        scaler = fit_scaler(train_df, ["cpu_usage"])
        scaler_path = tmp_path / "scaler.joblib"
        from ml.src.preprocessing import save_scaler, load_scaler

        save_scaler(scaler, str(scaler_path))
        loaded = load_scaler(str(scaler_path))
        assert np.allclose(scaler.mean_, loaded.mean_)
        assert np.allclose(scaler.scale_, loaded.scale_)


class TestPreprocessingPipeline:
    """Tests for the full preprocessing pipeline."""

    def test_pipeline_shapes(self, sample_df):
        result = preprocess_pipeline(
            sample_df, ["cpu_usage", "memory_usage", "disk_io"],
            PreprocessingConfig(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2),
        )
        n = len(sample_df)
        train_n = int(n * 0.6)
        val_n = int(n * 0.2)
        test_n = n - train_n - val_n

        assert result.train_scaled.shape == (train_n, 3)
        assert result.val_scaled.shape == (val_n, 3)
        assert result.test_scaled.shape == (test_n, 3)

    def test_pipeline_scaler_properties(self, sample_df):
        result = preprocess_pipeline(
            sample_df, ["cpu_usage", "memory_usage", "disk_io"],
            PreprocessingConfig(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2),
        )
        # Train should have ~0 mean, ~1 std
        assert np.isclose(result.train_scaled.mean(axis=0), 0.0, atol=1e-10).all()
        assert np.isclose(result.train_scaled.std(axis=0), 1.0, atol=1e-10).all()

    def test_pipeline_feature_columns(self, sample_df):
        result = preprocess_pipeline(
            sample_df, ["cpu_usage", "memory_usage"],
            PreprocessingConfig(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2),
        )
        assert result.feature_columns == ["cpu_usage", "memory_usage"]


class TestWindowing:
    """Tests for sliding window generation."""

    def test_window_shape(self):
        values = np.random.randn(100, 3).astype(np.float32)
        result = make_windows(values, window_size=30, stride=1)
        assert result.windows.shape == (71, 30, 3)
        assert result.window_size == 30
        assert result.n_features == 3

    def test_stride(self):
        values = np.random.randn(100, 2).astype(np.float32)
        result = make_windows(values, window_size=10, stride=5)
        # windows end at 10, 15, 20, ..., 100 → (100-10)/5 + 1 = 19
        expected = (100 - 10) // 5 + 1
        assert result.windows.shape[0] == expected

    def test_window_size_too_large(self):
        values = np.random.randn(10, 2).astype(np.float32)
        with pytest.raises(ValueError, match="cannot exceed"):
            make_windows(values, window_size=20, stride=1)

    def test_timestamps_mapping(self):
        values = np.random.randn(50, 2).astype(np.float32)
        timestamps = pd.date_range("2026-01-01", periods=50, freq="min")
        result = make_windows(values, timestamps, window_size=10, stride=1)
        assert result.end_timestamps is not None
        assert len(result.end_timestamps) == len(result.windows)
        # First window ends at index 9
        assert result.end_timestamps[0] == timestamps[9]
        # Last window ends at index 49
        assert result.end_timestamps[-1] == timestamps[49]

    def test_align_flags_to_rows(self):
        from ml.src.windowing import align_anomaly_flags_to_rows

        window_flags = np.array([True, False, True])
        end_indices = np.array([9, 19, 29])
        aligned = align_anomaly_flags_to_rows(window_flags, end_indices, 50)
        assert aligned[9] == True
        assert aligned[19] == False
        assert aligned[29] == True
        assert aligned[0] == False
        assert aligned.sum() == 2


class TestModel:
    """Tests for the LSTM Autoencoder model."""

    def test_model_forward_shape(self):
        from ml.src.model import LSTMAutoencoder

        model = LSTMAutoencoder(n_features=5, hidden_size=32, latent_dim=16)
        x = np.random.randn(8, 30, 5).astype(np.float32)
        import torch
        x_tensor = torch.tensor(x)
        output = model(x_tensor)
        assert output.shape == (8, 30, 5)

    def test_model_save_load(self, tmp_path):
        from ml.src.model import LSTMAutoencoder

        model = LSTMAutoencoder(n_features=5, hidden_size=32, latent_dim=16)
        model_path = tmp_path / "model.pt"
        model.save(str(model_path))

        loaded = LSTMAutoencoder.load(str(model_path))
        assert loaded.n_features == 5
        assert loaded.hidden_size == 32
        assert loaded.latent_dim == 16

    def test_reconstruction_error_shape(self):
        from ml.src.model import reconstruction_error

        orig = np.random.randn(10, 30, 5).astype(np.float32)
        recon = orig + np.random.randn(10, 30, 5).astype(np.float32) * 0.1
        errors = reconstruction_error(orig, recon)
        assert errors.shape == (10,)
        assert np.all(errors >= 0)
