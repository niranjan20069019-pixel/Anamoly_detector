# evaluate.py
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def calculate_mape(y_true, y_pred):
    # Safe MAPE calculation handling near-zero denominators
    epsilon = 1e-8
    return np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + epsilon))) * 100

def evaluate_forecast(y_true, y_pred, feature_names):
    """
    Evaluates forecast output dimensions:
    y_true: [N, horizon, num_features]
    y_pred: [N, horizon, num_features]
    """
    metrics = {}
    num_features = y_true.shape[2]
    
    for idx, name in enumerate(feature_names):
        true_flat = y_true[:, :, idx].ravel()
        pred_flat = y_pred[:, :, idx].ravel()
        
        mae = mean_absolute_error(true_flat, pred_flat)
        mse = mean_squared_error(true_flat, pred_flat)
        rmse = np.sqrt(mse)
        r2 = r2_score(true_flat, pred_flat)
        mape = calculate_mape(true_flat, pred_flat)
        
        metrics[name] = {
            'MAE': float(mae),
            'MSE': float(mse),
            'RMSE': float(rmse),
            'R2': float(r2),
            'MAPE': float(mape)
        }
        
    # Overall Metrics across all sensors
    overall_true = y_true.ravel()
    overall_pred = y_pred.ravel()
    metrics['Overall'] = {
        'MAE': float(mean_absolute_error(overall_true, overall_pred)),
        'MSE': float(mean_squared_error(overall_true, overall_pred)),
        'RMSE': float(np.sqrt(mean_squared_error(overall_true, overall_pred))),
        'R2': float(r2_score(overall_true, overall_pred)),
        'MAPE': float(calculate_mape(overall_true, overall_pred))
    }
    
    return metrics
