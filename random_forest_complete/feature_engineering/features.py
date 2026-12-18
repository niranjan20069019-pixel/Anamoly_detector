import pandas as pd
import numpy as np
from typing import List

class IndustrialFeatureEngineer:
    def __init__(self, feature_cols: List[str], lag_steps: int = 3, rolling_window: int = 5, timestamp_col: str = 'timestamp'):
        self.feature_cols = feature_cols
        self.lag_steps = lag_steps
        self.rolling_window = rolling_window
        self.timestamp_col = timestamp_col
        
    def generate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Feature engineering strictly avoiding target leakage (no future info)."""
        df = df.copy()
        engineered_cols = []
        
        for col in self.feature_cols:
            if col not in df.columns:
                continue
            # Lag features
            for lag in range(1, self.lag_steps + 1):
                lag_col_name = f"{col}_lag_{lag}"
                df[lag_col_name] = df[col].shift(lag)
                engineered_cols.append(lag_col_name)
                
            # Rolling metrics
            df[f"{col}_roll_mean"] = df[col].shift(1).rolling(window=self.rolling_window).mean()
            df[f"{col}_roll_std"] = df[col].shift(1).rolling(window=self.rolling_window).std()
            df[f"{col}_roll_max"] = df[col].shift(1).rolling(window=self.rolling_window).max()
            df[f"{col}_roll_min"] = df[col].shift(1).rolling(window=self.rolling_window).min()
            engineered_cols.extend([
                f"{col}_roll_mean", f"{col}_roll_std", f"{col}_roll_max", f"{col}_roll_min"
            ])
            
            # Rate of change / Sensor differences
            df[f"{col}_diff_1"] = df[col] - df[col].shift(1)
            engineered_cols.append(f"{col}_diff_1")
            
        # Fill values created by rolling/lag shifts
        df.fillna(method='bfill', inplace=True)
        df.fillna(0.0, inplace=True)
        
        return df

print('features.py written successfully.')
