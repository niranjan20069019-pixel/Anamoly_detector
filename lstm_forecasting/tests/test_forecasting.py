# test_forecasting.py
import unittest
import torch
import numpy as np
import pandas as pd
import os
from lstm_forecasting.config import Config
from lstm_forecasting.models.lstm_forecaster import PyTorchLSTMForecaster
from lstm_forecasting.preprocessing.preprocess import DataPreprocessor
from lstm_forecasting.forecasting.forecast import LSTMForecasterWrapper
from lstm_forecasting.anomaly_detection.residual_detector import ResidualDeviationDetector

class TestForecastingSystem(unittest.TestCase):
    def setUp(self):
        self.config = Config()
        self.config.EPOCHS = 2
        self.config.INPUT_SEQUENCE_LENGTH = 10
        self.config.FORECAST_HORIZON = 3
        
        # Generate a small sample test set
        timestamps = pd.date_range(start="2023-01-01", periods=50, freq="T")
        data = {
            'Timestamp': timestamps,
            'Temperature': np.random.randn(50),
            'Pressure': np.random.randn(50),
            'Flow': np.random.randn(50),
            'Vibration': np.random.randn(50),
            'Voltage': np.random.randn(50),
            'Current': np.random.randn(50)
        }
        self.df = pd.DataFrame(data)

    def test_model_initialization_and_forward_pass(self):
        model = PyTorchLSTMForecaster(
            num_features=6,
            seq_len=10,
            horizon=3
        )
        test_input = torch.randn(4, 10, 6)
        output = model(test_input)
        self.assertEqual(output.shape, (4, 3, 6))

    def test_preprocessing_and_pipeline_execution(self):
        preprocessor = DataPreprocessor(self.config)
        clean_df = preprocessor.clean_and_load(self.df)
        scaled_df = preprocessor.fit_transform(clean_df)
        X, y, X_ts, y_ts = preprocessor.create_sequences(scaled_df)
        
        self.assertEqual(X.shape[1], self.config.INPUT_SEQUENCE_LENGTH)
        self.assertEqual(y.shape[1], self.config.FORECAST_HORIZON)
        self.assertEqual(X.shape[2], 6)

    def test_pipeline_fit_predict_and_persistence(self):
        # Train with a tiny split validation pipeline
        train_df = self.df.iloc[:30]
        val_df = self.df.iloc[30:]
        
        wrapper = LSTMForecasterWrapper(self.config)
        wrapper.fit(train_df, val_df)
        
        # Confirm artifacts folder writes
        self.assertTrue(os.path.exists(self.config.MODEL_PATH))
        self.assertTrue(os.path.exists(self.config.SCALER_PATH))
        
        # Run prediction checks
        y_true, y_pred, y_ts = wrapper.predict(val_df)
        self.assertEqual(y_pred.shape[2], 6)
        
        # Anomaly Detector validation
        detector = ResidualDeviationDetector(self.config)
        detector.fit_thresholds(y_true, y_pred)
        dev_df = detector.detect(y_true, y_pred, y_ts)
        self.assertFalse(dev_df.empty)
