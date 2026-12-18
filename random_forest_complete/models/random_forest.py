import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, precision_recall_curve
from typing import Dict, Any, List, Optional
import logging

# Correcting module resolution imports
from random_forest_module.config import RFModelConfig
from random_forest_module.feature_engineering.features import IndustrialFeatureEngineer

logger = logging.getLogger(__name__)

class IndustrialRandomForest:
    def __init__(self, config: RFModelConfig):
        self.config = config
        self.model = RandomForestClassifier(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            min_samples_split=self.config.min_samples_split,
            min_samples_leaf=self.config.min_samples_leaf,
            max_features=self.config.max_features,
            class_weight=self.config.class_weight,
            random_state=self.config.random_state,
            n_jobs=self.config.n_jobs
        )
        self.feature_cols: List[str] = []
        self.is_fitted = False
        
    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.feature_cols = list(X.columns)
        logger.info(f"Training Random Forest with {len(self.feature_cols)} features and shape {X.shape}")
        self.model.fit(X, y)
        self.is_fitted = True
        
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("The model must be fitted before running prediction!")
        # Align columns to guarantee same execution order as training
        return self.model.predict_proba(X[self.feature_cols])
        
    def predict(self, X: pd.DataFrame, threshold: Optional[float] = None) -> np.ndarray:
        proba = self.predict_proba(X)[:, 1]
        t = threshold if threshold is not None else self.config.classification_threshold
        return (proba >= t).astype(int)
        
    def calibrate_threshold(self, X_val: pd.DataFrame, y_val: pd.Series) -> float:
        """Selects the threshold that optimizes F1-Score on Validation Data to avoid leakage."""
        proba = self.predict_proba(X_val)[:, 1]
        precisions, recalls, thresholds = precision_recall_curve(y_val, proba)
        
        # Calculate F1
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
        best_idx = np.argmax(f1_scores)
        # If array is empty, fallback to default
        if len(thresholds) > 0 and best_idx < len(thresholds):
            self.config.classification_threshold = float(thresholds[best_idx])
        logger.info(f"Optimized classification threshold calibrated to: {self.config.classification_threshold:.4f}")
        return self.config.classification_threshold

    def save_model(self, base_path: str):
        os.makedirs(base_path, exist_ok=True)
        joblib.dump(self.model, os.path.join(base_path, 'random_forest_model.joblib'))
        
        metadata = {
            "feature_cols": self.feature_cols,
            "config": self.config.to_dict()
        }
        with open(os.path.join(base_path, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=4)
        logger.info(f"Model and metadata saved successfully at {base_path}")
            
    @classmethod
    def load_model(cls, base_path: str) -> 'IndustrialRandomForest':
        with open(os.path.join(base_path, 'metadata.json'), 'r') as f:
            metadata = json.load(f)
            
        config = RFModelConfig.from_dict(metadata['config'])
        instance = cls(config)
        instance.model = joblib.load(os.path.join(base_path, 'random_forest_model.joblib'))
        instance.feature_cols = metadata['feature_cols']
        instance.is_fitted = True
        logger.info("Model and metadata loaded successfully.")
        return instance

print('random_forest.py written successfully with absolute package imports.')
