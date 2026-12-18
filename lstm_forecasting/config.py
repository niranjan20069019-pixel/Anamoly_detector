# config.py
import os

class Config:
    # File Paths
    ARTIFACT_DIR = os.path.join(os.path.dirname(__file__), 'artifacts')
    MODEL_PATH = os.path.join(ARTIFACT_DIR, 'lstm_forecaster.pth')
    SCALER_PATH = os.path.join(ARTIFACT_DIR, 'scaler.pkl')
    CONFIG_PATH = os.path.join(ARTIFACT_DIR, 'config.json')
    FEATURES_PATH = os.path.join(ARTIFACT_DIR, 'feature_columns.json')
    METADATA_PATH = os.path.join(ARTIFACT_DIR, 'training_metadata.json')
    THRESHOLDS_PATH = os.path.join(ARTIFACT_DIR, 'forecast_thresholds.json')

    # Dataset Settings
    TIMESTAMP_COL = 'Timestamp'
    SENSOR_COLS = ['Temperature', 'Pressure', 'Flow', 'Vibration', 'Voltage', 'Current']

    # LSTM Hyperparameters
    INPUT_SEQUENCE_LENGTH = 60
    FORECAST_HORIZON = 10
    HIDDEN_DIM = 128
    NUM_LAYERS = 2
    DROPOUT = 0.2
    
    # Training Parameters
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001
    EPOCHS = 10  # Kept lower for demonstrative training verification; set higher in production
    EARLY_STOPPING_PATIENCE = 5
