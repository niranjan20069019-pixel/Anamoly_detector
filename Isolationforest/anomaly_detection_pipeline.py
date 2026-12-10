import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

class IsolationForestPipeline:
    def __init__(self, contamination=0.05, random_state=42):
        self.contamination = contamination
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = None
        self.sensor_cols = []
        
    def fit_preprocess(self, df, timestamp_col='timestamp', manual_sensors=None):
        df_clean = df.copy()
        df_clean[timestamp_col] = pd.to_datetime(df_clean[timestamp_col])
        df_clean = df_clean.sort_values(by=timestamp_col).reset_index(drop=True)
        df_clean = df_clean.drop_duplicates(subset=[timestamp_col])
        
        if manual_sensors:
            self.sensor_cols = manual_sensors
        else:
            self.sensor_cols = [
                col for col in df_clean.columns 
                if col != timestamp_col and col != 'ground_truth' and pd.api.types.is_numeric_dtype(df_clean[col])
            ]
            
        df_clean[self.sensor_cols] = df_clean[self.sensor_cols].ffill().bfill()
        scaled_features = self.scaler.fit_transform(df_clean[self.sensor_cols])
        return df_clean, scaled_features
    
    def train(self, scaled_features):
        self.model = IsolationForest(
            contamination=self.contamination, 
            random_state=self.random_state,
            n_estimators=100
        )
        self.model.fit(scaled_features)
        
    def predict(self, df_clean, scaled_features):
        preds = self.model.predict(scaled_features)
        df_clean['anomaly_predicted'] = np.where(preds == -1, 1, 0)
        df_clean['anomaly_score'] = -self.model.decision_function(scaled_features)
        return df_clean

if __name__ == '__main__':
    print("Isolation Forest Anomaly Detection Pipeline Initialized.")
