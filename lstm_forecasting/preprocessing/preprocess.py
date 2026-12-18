# preprocess.py
import numpy as np
import pandas as pd
import pickle
import os
from sklearn.preprocessing import StandardScaler

class DataPreprocessor:
    def __init__(self, config):
        self.config = config
        self.scaler = StandardScaler()
        self.feature_cols = config.SENSOR_COLS
        self.timestamp_col = config.TIMESTAMP_COL
        
    def clean_and_load(self, filepath_or_df):
        if isinstance(filepath_or_df, str):
            df = pd.read_csv(filepath_or_df)
        else:
            df = filepath_or_df.copy()
            
        # Handle infinite and missing values
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.ffill(inplace=True)
        df.bfill(inplace=True)
        
        # Timestamp Parsing and Chronological Sorting
        df[self.timestamp_col] = pd.to_datetime(df[self.timestamp_col])
        df = df.sort_values(by=self.timestamp_col).reset_index(drop=True)
        
        return df

    def fit_transform(self, df):
        self.scaler.fit(df[self.feature_cols])
        scaled_features = self.scaler.transform(df[self.feature_cols])
        scaled_df = df.copy()
        scaled_df[self.feature_cols] = scaled_features
        return scaled_df

    def transform(self, df):
        scaled_features = self.scaler.transform(df[self.feature_cols])
        scaled_df = df.copy()
        scaled_df[self.feature_cols] = scaled_features
        return scaled_df

    def create_sequences(self, df):
        """
        Generates multivariate sliding windows for LSTM forecasting.
        Features sequence shape: (N, seq_len, num_features)
        Target sequence shape: (N, forecast_horizon, num_features)
        """
        feature_data = df[self.feature_cols].values
        timestamps = df[self.timestamp_col].values
        
        X, y, X_timestamps, y_timestamps = [], [], [], []
        
        seq_len = self.config.INPUT_SEQUENCE_LENGTH
        horizon = self.config.FORECAST_HORIZON
        
        for i in range(len(feature_data) - seq_len - horizon + 1):
            X.append(feature_data[i : i + seq_len])
            y.append(feature_data[i + seq_len : i + seq_len + horizon])
            X_timestamps.append(timestamps[i : i + seq_len])
            y_timestamps.append(timestamps[i + seq_len : i + seq_len + horizon])
            
        return np.array(X), np.array(y), np.array(X_timestamps), np.array(y_timestamps)

    def save_scaler(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self.scaler, f)

    def load_scaler(self, path):
        with open(path, 'rb') as f:
            self.scaler = pickle.load(f)
