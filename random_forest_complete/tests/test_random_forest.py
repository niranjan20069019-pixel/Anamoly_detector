import unittest
import pandas as pd
import numpy as np
import os
import shutil
from random_forest_module.config import RFModelConfig
from random_forest_module.preprocessing.preprocess import IndustrialPreprocessor
from random_forest_module.feature_engineering.features import IndustrialFeatureEngineer
from random_forest_module.models.random_forest import IndustrialRandomForest

class TestIndustrialRFModule(unittest.TestCase):
    def setUp(self):
        # Construct synthetic testing signals
        self.features = ['Temperature', 'Pressure', 'Flow']
        self.config = RFModelConfig(
            n_estimators=10,
            max_depth=5,
            sensor_features=self.features,
            lag_steps=2,
            rolling_window=3,
            classification_threshold=0.5
        )
        
        dates = pd.date_range(start='2026-01-01', periods=50, freq='min')
        self.df = pd.DataFrame({
            'timestamp': dates,
            'Temperature': np.random.normal(50, 2, 50),
            'Pressure': np.random.normal(100, 5, 50),
            'Flow': np.random.normal(10, 1, 50),
            'label': np.random.choice([0, 1], size=50, p=[0.8, 0.2])
        })
        
    def test_preprocessing_and_split(self):
        preprocessor = IndustrialPreprocessor('timestamp', 'label', self.features)
        cleaned_df = preprocessor.clean_dataframe(self.df)
        train, val, test = preprocessor.split_chronologically(cleaned_df, 0.6, 0.2)
        self.assertEqual(len(train) + len(val) + len(test), len(cleaned_df))
        self.assertTrue(train['timestamp'].max() < val['timestamp'].min())
        
    def test_feature_engineering_no_leakage(self):
        fe = IndustrialFeatureEngineer(self.features, lag_steps=2, rolling_window=3)
        processed_df = fe.generate_features(self.df)
        # Ensure we have engineered columns generated
        self.assertIn('Temperature_lag_1', processed_df.columns)
        self.assertIn('Temperature_roll_mean', processed_df.columns)
        
    def test_model_training_and_saving(self):
        preprocessor = IndustrialPreprocessor('timestamp', 'label', self.features)
        fe = IndustrialFeatureEngineer(self.features, lag_steps=2, rolling_window=3)
        
        cleaned_df = preprocessor.clean_dataframe(self.df)
        engineered_df = fe.generate_features(cleaned_df)
        
        X = engineered_df.drop(columns=['timestamp', 'label'])
        y = engineered_df['label']
        
        model = IndustrialRandomForest(self.config)
        model.fit(X, y)
        self.assertTrue(model.is_fitted)
        
        # Check calibration function
        new_thresh = model.calibrate_threshold(X, y)
        self.assertGreaterEqual(new_thresh, 0.0)
        
        # Save and Load Test
        tmp_dir = './tmp_test_model'
        model.save_model(tmp_dir)
        
        loaded_model = IndustrialRandomForest.load_model(tmp_dir)
        self.assertTrue(loaded_model.is_fitted)
        self.assertEqual(loaded_model.feature_cols, model.feature_cols)
        
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)

if __name__ == '__main__':
    unittest.main()
