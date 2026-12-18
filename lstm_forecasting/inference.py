# inference.py
import pandas as pd
from lstm_forecasting.config import Config
from lstm_forecasting.forecasting.forecast import LSTMForecasterWrapper

# Quick helper to verify integration as specified in Section 11 of requirement brief.
def run_simple_inference(test_df):
    config = Config()
    forecaster = LSTMForecasterWrapper(config)
    forecaster.load_saved_model()
    
    # Generate future multi-step predictions
    future_forecast_df = forecaster.forecast_future(test_df)
    return future_forecast_df
