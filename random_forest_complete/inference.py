import os
import pandas as pd
import numpy as np
from random_forest_module.models.random_forest import IndustrialRandomForest
from random_forest_module.feature_engineering.features import IndustrialFeatureEngineer
from random_forest_module.preprocessing.preprocess import IndustrialPreprocessor
from random_forest_module.config import RFModelConfig

class IndustrialInferenceEngine:
    def __init__(self, artifacts_dir: str):
        self.model = IndustrialRandomForest.load_model(artifacts_dir)
        self.config = self.model.config
        self.feature_engineer = IndustrialFeatureEngineer(
            feature_cols=self.config.sensor_features,
            lag_steps=self.config.lag_steps,
            rolling_window=self.config.rolling_window,
            timestamp_col=self.config.timestamp_col
        )
        self.preprocessor = IndustrialPreprocessor(
            timestamp_col=self.config.timestamp_col,
            label_col=self.config.label_col,
            feature_cols=self.config.sensor_features
        )
        
    def predict_dataframe(self, input_df: pd.DataFrame) -> pd.DataFrame:
        """Process raw input and return the standardized hybrid anomaly record format."""
        df_clean = self.preprocessor.clean_dataframe(input_df)
        
        if self.config.enable_feature_engineering:
            df_feat = self.feature_engineer.generate_features(df_clean)
            features_to_use = [col for col in df_feat.columns if col in self.model.feature_cols]
        else:
            df_feat = df_clean
            features_to_use = self.config.sensor_features
            
        probabilities = self.model.predict_proba(df_feat[features_to_use])[:, 1]
        predictions = (probabilities >= self.config.classification_threshold).astype(bool)
        
        results = pd.DataFrame({
            'timestamp': df_clean[self.config.timestamp_col],
            'model_name': 'random_forest',
            'anomaly_score': probabilities,
            'is_anomaly': predictions
        })
        return results

print('inference.py written successfully with absolute package imports.')
