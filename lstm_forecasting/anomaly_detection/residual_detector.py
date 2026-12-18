# residual_detector.py
import numpy as np
import pandas as pd
import json

class ResidualDeviationDetector:
    def __init__(self, config):
        self.config = config
        self.thresholds = {}
        
    def fit_thresholds(self, y_val, y_pred_val):
        """
        Calculates 99th percentile absolute residual on validation dataset.
        """
        num_features = y_val.shape[2]
        for i, name in enumerate(self.config.SENSOR_COLS):
            residuals = np.abs(y_val[:, :, i] - y_pred_val[:, :, i])
            # Save 99th percentile residual as deviation threshold
            self.thresholds[name] = float(np.percentile(residuals, 99))
            
        # Save deviation thresholds config
        with open(self.config.THRESHOLDS_PATH, 'w') as f:
            json.dump(self.thresholds, f, indent=4)
            
    def load_thresholds(self):
        with open(self.config.THRESHOLDS_PATH, 'r') as f:
            self.thresholds = json.load(f)
            
    def detect(self, y_true, y_pred, y_timestamps):
        """
        Computes point-by-point residual anomalies.
        Returns structured records of validation deviations.
        """
        records = []
        num_samples, horizon, num_features = y_true.shape
        
        for s in range(num_samples):
            for h in range(horizon):
                timestamp = y_timestamps[s, h]
                for f, name in enumerate(self.config.SENSOR_COLS):
                    true_val = y_true[s, h, f]
                    pred_val = y_pred[s, h, f]
                    residual = abs(true_val - pred_val)
                    threshold = self.thresholds.get(name, 1.0)
                    
                    records.append({
                        'timestamp': pd.to_datetime(timestamp),
                        'sensor_name': name,
                        'actual_value': float(true_val),
                        'predicted_value': float(pred_val),
                        'absolute_residual': float(residual),
                        'deviation_threshold': float(threshold),
                        'deviation_flag': int(residual > threshold)
                    })
                    
        return pd.DataFrame(records)
