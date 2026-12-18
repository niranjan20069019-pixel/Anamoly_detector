# Multivariate LSTM Forecasting Module

## Overview
This is a production-grade, modular, reusable multivariate LSTM forecasting architecture designed for industrial sensor applications. It models sequential dynamics and forecasts multiple sensor channels simultaneously.

## Features
1. **Multivariate Input/Output**: Supports dynamic configurations for sensor channels and timeline indices.
2. **Advanced PyTorch LSTM**: Implements customizable dropout rates, layered hierarchies, and robust early stopping mechanics.
3. **Evaluation Metrics**: Comprehensive execution coverage tracking overall and target-specific KPIs: MAE, MSE, RMSE, R² Score, and MAPE.
4. **Residual Anomaly Indication**: Flags operational deviations safely with dynamic evaluation percentiles.

## Directory Layout
```
lstm_forecasting/
├── models/                # PyTorch neural layers
├── preprocessing/         # Sliding window generator & pipeline cleaners
├── training/              # Optimization loop modules
├── forecasting/           # Prediction and production wrappers
├── evaluation/            # Validation evaluation computations
├── anomaly_detection/     # Deviation Residual threshold evaluators
├── artifacts/             # Model weight checkpoints and scalers
└── tests/                 # Automated validation assertions
```

## Example Command Execution
```bash
python -m unittest discover -s lstm_forecasting/tests
