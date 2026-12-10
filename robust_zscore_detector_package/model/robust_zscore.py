import numpy as np
import pandas as pd
import json

class RobustZScoreDetector:
    def __init__(self, threshold=3.5, sensors=None):
        self.threshold = threshold
        self.sensors = sensors if sensors is not None else []
        self.medians = {}
        self.mads = {}

    def fit(self, df_train: pd.DataFrame, label_col=None):
        normal_train = df_train
        if label_col and label_col in df_train.columns:
            normal_train = df_train[df_train[label_col] == 0]

        for sensor in self.sensors:
            values = normal_train[sensor].dropna().values
            if len(values) == 0:
                raise ValueError(f"No valid training data for sensor: {sensor}")
            median = float(np.median(values))
            mad = float(np.median(np.abs(values - median)))
            if mad == 0:
                mad = 1e-5
            self.medians[sensor] = median
            self.mads[sensor] = mad

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_out = df.copy()
        anomaly_cols = []
        for sensor in self.sensors:
            if sensor not in self.medians:
                raise ValueError(f"Model has not been fitted for sensor: {sensor}. Load baseline or run fit.")
            median = self.medians[sensor]
            mad = self.mads[sensor]
            val = df[sensor].values
            z_score = 0.6745 * (val - median) / mad
            df_out[f'{sensor}_ZScore'] = z_score
            df_out[f'{sensor}_Anomaly'] = np.abs(z_score) > self.threshold
            anomaly_cols.append(f'{sensor}_Anomaly')

        df_out['Anomalous_Sensors_Count'] = df_out[anomaly_cols].sum(axis=1)
        df_out['Predicted_Anomaly'] = (df_out['Anomalous_Sensors_Count'] > 0).astype(int)
        return df_out

    def save_baseline_to_json(self, filepath: str):
        baseline_dict = {
            'medians': self.medians,
            'mads': self.mads
        }
        with open(filepath, 'w') as f:
            json.dump(baseline_dict, f, indent=4)

    def load_baseline_from_json(self, filepath: str):
        with open(filepath, 'r') as f:
            baseline_dict = json.load(f)
        self.medians = baseline_dict['medians']
        self.mads = baseline_dict['mads']