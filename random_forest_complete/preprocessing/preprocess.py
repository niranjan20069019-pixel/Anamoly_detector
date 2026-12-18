import pandas as pd
import numpy as np
from typing import Tuple, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IndustrialPreprocessor:
    def __init__(self, timestamp_col: str, label_col: str, feature_cols: List[str]):
        self.timestamp_col = timestamp_col
        self.label_col = label_col
        self.feature_cols = feature_cols
        
    def load_and_clean_data(self, filepath: str) -> pd.DataFrame:
        """Loads CSV, parses timestamps, handles sorting, missing, and infinite values."""
        df = pd.read_csv(filepath)
        return self.clean_dataframe(df)
        
    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # Timestamp processing
        if self.timestamp_col in df.columns:
            df[self.timestamp_col] = pd.to_datetime(df[self.timestamp_col])
            df = df.sort_values(by=self.timestamp_col).reset_index(drop=True)
            # Handle duplicate timestamps by taking the average of numeric features
            df = df.groupby(self.timestamp_col, as_index=False).mean()
        
        # Handle inf values
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Handle missing values sequentially (forward fill, backward fill, fallback to 0)
        df[self.feature_cols] = df[self.feature_cols].ffill().bfill().fillna(0.0)
        
        # Label alignment mapping standard
        if self.label_col in df.columns:
            # Map target labels strictly: 0 -> Normal, 1 -> Anomaly
            df[self.label_col] = df[self.label_col].astype(int)
            df[self.label_col] = np.where(df[self.label_col] > 0, 1, 0)
            
        return df
        
    def split_chronologically(self, df: pd.DataFrame, train_ratio: float = 0.6, val_ratio: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Chronological split without random mixing of series to avoid data leakage."""
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()
        
        logger.info(f"Splits generated chronologically: Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        return train_df, val_df, test_df

print('preprocess.py written successfully.')
