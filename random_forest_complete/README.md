# Random Forest Classifier Anomaly Detection Module

## 1. Description
A modular, production-grade Random Forest training & inference pipeline designed for real-time and batch industrial sensor anomaly classification.

## 2. Key Differences from Isolation Forest
Unlike **Isolation Forest** (an unsupervised clustering-based technique that isolates points based on partitioning distances), **Random Forest** is a **supervised ensemble method** that learns complex class boundaries from ground-truth historical tags, optimizing the target decision boundaries.

## 3. Label Alignment Standard
- `0`: Normal state
- `1`: Anomaly state

## 4. Run Training
```python
from training.train import run_pipeline
run_pipeline('path_to_dataset.csv', 'artifacts/', 'reports/')
```

## 5. Standardized Integration Example
```python
from inference import IndustrialInferenceEngine
engine = IndustrialInferenceEngine('artifacts/')
predictions_df = engine.predict_dataframe(input_df)
