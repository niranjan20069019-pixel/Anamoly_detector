import os
import pandas as pd
import numpy as np
from random_forest_module.config import RFModelConfig
from random_forest_module.preprocessing.preprocess import IndustrialPreprocessor
from random_forest_module.feature_engineering.features import IndustrialFeatureEngineer
from random_forest_module.models.random_forest import IndustrialRandomForest
from random_forest_module.evaluation.evaluate import evaluate_predictions, save_feature_importance
import logging

logger = logging.getLogger(__name__)

def run_pipeline(data_path: str, output_artifacts_dir: str, output_reports_dir: str):
    # 1. Initialize configuration
    config = RFModelConfig()
    
    # 2. Preprocess dataset
    preprocessor = IndustrialPreprocessor(
        timestamp_col=config.timestamp_col,
        label_col=config.label_col,
        feature_cols=config.sensor_features
    )
    
    df = preprocessor.load_and_clean_data(data_path)
    train_df, val_df, test_df = preprocessor.split_chronologically(df)
    
    # 3. Apply Feature Engineering strictly to avoid lookahead leakage
    fe = IndustrialFeatureEngineer(
        feature_cols=config.sensor_features,
        lag_steps=config.lag_steps,
        rolling_window=config.rolling_window,
        timestamp_col=config.timestamp_col
    )
    
    train_feat = fe.generate_features(train_df)
    val_feat = fe.generate_features(val_df)
    test_feat = fe.generate_features(test_df)
    
    # Prepare train/val/test data splits
    drop_cols = [config.timestamp_col, config.label_col]
    feature_cols = [c for c in train_feat.columns if c not in drop_cols]
    
    X_train, y_train = train_feat[feature_cols], train_feat[config.label_col]
    X_val, y_val = val_feat[feature_cols], val_feat[config.label_col]
    X_test, y_test = test_feat[feature_cols], test_feat[config.label_col]
    
    # 4. Fit Random Forest Classifier
    rf_module = IndustrialRandomForest(config)
    rf_module.fit(X_train, y_train)
    
    # 5. Calibrate threshold using validation data
    rf_module.calibrate_threshold(X_val, y_val)
    
    # 6. Evaluate and save metrics/plots using optimized decision threshold
    test_preds = rf_module.predict(X_test)
    test_probs = rf_module.predict_proba(X_test)[:, 1]
    
    metrics = evaluate_predictions(y_test, test_preds, test_probs, output_reports_dir)
    save_feature_importance(rf_module.model, feature_cols, output_reports_dir)
    
    # Save final model state & persistence configurations
    rf_module.save_model(output_artifacts_dir)
    
    print(f"Pipeline process completed. Test evaluation metrics: {metrics}")

if __name__ == '__main__':
    # For direct execution, we can train on a synthetic dataset
    pass
