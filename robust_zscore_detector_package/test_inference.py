import pandas as pd
import json
from model.robust_zscore import RobustZScoreDetector
from utils.data_preprocessing import preprocess_iot_data

# Load configuration
with open('robust_zscore_config.json', 'r') as f:
    config = json.load(f)

# Initialize detector with config parameters
detector = RobustZScoreDetector(threshold=config['threshold'], sensors=config['sensors'])

# Load precalculated baseline directly - NO RE-TRAINING REQUIRED
detector.load_baseline_from_json('model/robust_zscore_baseline.json')
print("Loaded baseline parameters successfully.")

# Load and preprocess sample test data stream
df_raw = pd.read_csv('data/sample_industrial_data.csv')
df_cleaned = preprocess_iot_data(df_raw, timestamp_col=config['timestamp_col'], numeric_cols=config['sensors'])

# Perform inference and extract anomaly metrics
results = detector.transform(df_cleaned)

print(f"Total items scanned: {len(results)}")
print(f"Anomalies flagged: {results['Predicted_Anomaly'].sum()}")
print("Sample outputs:")
print(results[results['Predicted_Anomaly'] == 1][[config['timestamp_col'], 'Anomalous_Sensors_Count']].head())