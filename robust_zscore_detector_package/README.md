# Robust Z-Score Anomaly Detector for Industrial IoT

This project implements a Robust Z-Score algorithm utilizing robust estimators (Median and Median Absolute Deviation) to perform multivariate cyber-physical attack and anomaly detection on industrial time-series feeds.

## Project Layout
```
industrial_iot_anomaly_detector/
│
├── robust_zscore_config.json        # Global threshold and sensor monitoring parameters
├── test_inference.py                # Validation script (load parameters & run predictions)
├── model/
│   ├── robust_zscore.py             # Core Robust Z-Score model module
│   └── robust_zscore_baseline.json  # Pre-trained saved Median & MAD parameters
├── utils/
│   └── data_preprocessing.py        # Cleans, deduplicates, parses timestamps
└── data/
    └── sample_industrial_data.csv   # Simulation of multivariate industrial dataset
```

## Installation
Install standard analytical libraries:
```bash
pip install numpy pandas
```

## Quick Start - Offline Inference
Run the inference test script which loads the saved metrics JSON without rebuilding statistics:
```bash
python test_inference.py
```

*Note: This simulated dataset acts as a functional playground representing typical thermodynamic cycles and continuous systems found in SWaT and HAI.*