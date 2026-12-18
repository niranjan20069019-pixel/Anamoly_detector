# forecast.py
import torch
import numpy as np
import pandas as pd
import json
import os
from lstm_forecasting.models.lstm_forecaster import PyTorchLSTMForecaster
from lstm_forecasting.preprocessing.preprocess import DataPreprocessor

class LSTMForecasterWrapper:
    def __init__(self, config):
        self.config = config
        self.preprocessor = DataPreprocessor(config)
        self.model = PyTorchLSTMForecaster(
            num_features=len(config.SENSOR_COLS),
            seq_len=config.INPUT_SEQUENCE_LENGTH,
            horizon=config.FORECAST_HORIZON,
            hidden_dim=config.HIDDEN_DIM,
            num_layers=config.NUM_LAYERS,
            dropout=config.DROPOUT
        )
        
    def fit(self, train_df, val_df):
        # Preprocess dataset inputs
        train_clean = self.preprocessor.clean_and_load(train_df)
        val_clean = self.preprocessor.clean_and_load(val_df)
        
        train_scaled = self.preprocessor.fit_transform(train_clean)
        val_scaled = self.preprocessor.transform(val_clean)
        
        X_train, y_train, _, _ = self.preprocessor.create_sequences(train_scaled)
        X_val, y_val, _, _ = self.preprocessor.create_sequences(val_scaled)
        
        # Save configurations and preprocessing parameters
        self.preprocessor.save_scaler(self.config.SCALER_PATH)
        
        features_dict = {'feature_columns': self.config.SENSOR_COLS}
        with open(self.config.FEATURES_PATH, 'w') as f:
            json.dump(features_dict, f, indent=4)
            
        config_dict = {
            'input_sequence_length': self.config.INPUT_SEQUENCE_LENGTH,
            'forecast_horizon': self.config.FORECAST_HORIZON,
            'hidden_dim': self.config.HIDDEN_DIM,
            'num_layers': self.config.NUM_LAYERS,
            'dropout': self.config.DROPOUT
        }
        with open(self.config.CONFIG_PATH, 'w') as f:
            json.dump(config_dict, f, indent=4)
            
        from lstm_forecasting.training.train import Trainer
        trainer = Trainer(self.model, self.config)
        history = trainer.fit(X_train, y_train, X_val, y_val)
        return history
        
    def predict(self, test_df):
        test_clean = self.preprocessor.clean_and_load(test_df)
        test_scaled = self.preprocessor.transform(test_clean)
        
        X_test, y_test, X_ts, y_ts = self.preprocessor.create_sequences(test_scaled)
        
        self.model.eval()
        with torch.no_grad():
            tensor_x = torch.tensor(X_test, dtype=torch.float32)
            predictions_scaled = self.model(tensor_x).cpu().numpy()
            
        # Inverse-transform scaling layer
        num_samples, horizon, num_feats = predictions_scaled.shape
        y_pred = np.zeros_like(predictions_scaled)
        y_true = np.zeros_like(y_test)
        
        for step in range(horizon):
            y_pred[:, step, :] = self.preprocessor.scaler.inverse_transform(predictions_scaled[:, step, :])
            y_true[:, step, :] = self.preprocessor.scaler.inverse_transform(y_test[:, step, :])
            
        return y_true, y_pred, y_ts

    def forecast_future(self, latest_df):
        """
        Forecast the next 10 timestamps based strictly on the latest historical window
        """
        latest_clean = self.preprocessor.clean_and_load(latest_df)
        latest_scaled = self.preprocessor.transform(latest_clean)
        
        seq_len = self.config.INPUT_SEQUENCE_LENGTH
        recent_window = latest_scaled.tail(seq_len)
        
        recent_scaled_values = recent_window[self.config.SENSOR_COLS].values
        recent_tensor = torch.tensor(recent_scaled_values, dtype=torch.float32).unsqueeze(0)
        
        self.model.eval()
        with torch.no_grad():
            future_scaled_pred = self.model(recent_tensor).squeeze(0).cpu().numpy()
            
        future_pred = self.preprocessor.scaler.inverse_transform(future_scaled_pred)
        
        # Compute safe temporal index increments
        timestamps = pd.to_datetime(recent_window[self.config.TIMESTAMP_COL].values)
        freq = pd.infer_freq(timestamps)
        if freq is None:
            # Default index step increment fallback
            time_diff = timestamps[-1] - timestamps[-2]
            future_times = [timestamps[-1] + (i + 1) * time_diff for i in range(self.config.FORECAST_HORIZON)]
        else:
            future_times = pd.date_range(start=timestamps[-1], periods=self.config.FORECAST_HORIZON + 1, freq=freq)[1:]
            
        return pd.DataFrame(future_pred, columns=self.config.SENSOR_COLS, index=future_times)

    def load_saved_model(self):
        self.preprocessor.load_scaler(self.config.SCALER_PATH)
        self.model.load_state_dict(torch.load(self.config.MODEL_PATH, map_location='cpu'))
        self.model.eval()
