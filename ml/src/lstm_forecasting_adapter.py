"""LSTM Forecasting adapter.

Wraps the LSTM Forecasting module for integration with the analysis pipeline.
The forecasting model predicts future sensor values and calculates prediction
residuals. It is NOT an anomaly detection model by default.

Its residual-based anomaly signal can optionally enter the ensemble when
explicitly enabled via configuration.

Output contract (separate from anomaly detection models):
{
    "algorithm": "lstm_forecasting",
    "feature_columns": [...],
    "forecast_horizon": int,
    "forecasts": [
        {
            "timestamp": str,
            "sensor": str,
            "actual": float | None,
            "predicted": float,
            "residual": float | None,
        }
    ],
    "metrics": {
        "mae": float,
        "rmse": float,
        "mape": float | None,
    },
    "residual_anomaly_signal": {
        "enabled": bool,
        "timestamps": [...],
        "scores": [...],
        "flags": [...],
        "threshold": float,
    }
}
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


# ---------------------------------------------------------------------------
# PyTorch LSTM Forecaster model
# ---------------------------------------------------------------------------


class LSTMForecaster(nn.Module):
    """Multivariate LSTM Forecasting model.

    Input:  [batch, seq_len, n_features]
    Output: [batch, horizon, n_features]
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int,
        horizon: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_features = n_features
        self.seq_len = seq_len
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, horizon * n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = out[:, -1, :]           # [batch, hidden_dim]
        pred = self.fc(out)           # [batch, horizon * n_features]
        return pred.view(-1, self.horizon, self.n_features)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "n_features": self.n_features,
                "seq_len": self.seq_len,
                "horizon": self.horizon,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "LSTMForecaster":
        ckpt = torch.load(path, map_location=device)
        model = cls(
            n_features=ckpt["n_features"],
            seq_len=ckpt["seq_len"],
            horizon=ckpt["horizon"],
            hidden_dim=ckpt["hidden_dim"],
            num_layers=ckpt["num_layers"],
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        model.eval()
        return model


# ---------------------------------------------------------------------------
# Training function
# ---------------------------------------------------------------------------


def train_lstm_forecaster(
    df: pd.DataFrame,
    feature_columns: list[str],
    timestamp_column: str = "timestamp",
    seq_len: int = 30,
    horizon: int = 10,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-3,
    artifact_dir: str = "ml/artifacts/lstm_forecasting",
    device: str = "cpu",
) -> dict:
    """Train the LSTM Forecasting model.

    Splits data chronologically (70/15/15), fits scaler on train only.
    Returns paths to saved artifacts and evaluation metrics.
    """
    os.makedirs(artifact_dir, exist_ok=True)

    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    df_train = df.iloc[:train_end]
    df_val = df.iloc[train_end:val_end]
    df_test = df.iloc[val_end:]

    # Fit scaler on training data only
    scaler = StandardScaler()
    scaler.fit(df_train[feature_columns].values)

    train_scaled = scaler.transform(df_train[feature_columns].values)
    val_scaled = scaler.transform(df_val[feature_columns].values)
    test_scaled = scaler.transform(df_test[feature_columns].values)

    def _make_sequences(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(len(data) - seq_len - horizon + 1):
            X.append(data[i:i + seq_len])
            y.append(data[i + seq_len:i + seq_len + horizon])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    X_train, y_train = _make_sequences(train_scaled)
    X_val, y_val = _make_sequences(val_scaled)

    if len(X_train) == 0:
        raise ValueError(
            f"Not enough data for forecasting (need > seq_len+horizon = {seq_len+horizon} rows)."
        )

    model = LSTMForecaster(
        n_features=len(feature_columns),
        seq_len=seq_len,
        horizon=horizon,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_ds = torch.utils.data.TensorDataset(
        torch.tensor(X_train), torch.tensor(y_train)
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True
    )

    best_val_loss = float("inf")
    best_state = None
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            X_v = torch.tensor(X_val).to(device)
            y_v = torch.tensor(y_val).to(device)
            val_loss = criterion(model(X_v), y_v).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)

    # --- Compute test metrics ---
    model.eval()
    test_mae = test_rmse = None
    if len(df_test) > seq_len + horizon:
        X_test, y_test = _make_sequences(test_scaled)
        with torch.no_grad():
            X_t = torch.tensor(X_test).to(device)
            pred_test = model(X_t).cpu().numpy()
        # Inverse transform for per-feature metrics
        y_true_flat = y_test.reshape(-1, len(feature_columns))
        y_pred_flat = pred_test.reshape(-1, len(feature_columns))
        y_true_inv = scaler.inverse_transform(y_true_flat)
        y_pred_inv = scaler.inverse_transform(y_pred_flat)
        test_mae = float(np.mean(np.abs(y_true_inv - y_pred_inv)))
        test_rmse = float(np.sqrt(np.mean((y_true_inv - y_pred_inv) ** 2)))

    # --- Calibrate residual threshold (95th percentile on val residuals) ---
    residual_threshold = None
    if len(X_val) > 0:
        X_v_np = torch.tensor(X_val).to(device)
        with torch.no_grad():
            pred_val = model(X_v_np).cpu().numpy()
        residuals = np.sqrt(np.mean((y_val - pred_val) ** 2, axis=(1, 2)))
        residual_threshold = float(np.percentile(residuals, 95.0))

    # --- Save artifacts ---
    model_path = os.path.join(artifact_dir, "lstm_forecaster.pth")
    scaler_path = os.path.join(artifact_dir, "forecast_scaler.pkl")
    metadata_path = os.path.join(artifact_dir, "forecast_metadata.json")

    model.save(model_path)
    import joblib
    joblib.dump(scaler, scaler_path)

    metadata = {
        "feature_columns": list(feature_columns),
        "seq_len": seq_len,
        "horizon": horizon,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "best_val_loss": float(best_val_loss),
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "residual_threshold": residual_threshold,
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return {
        "algorithm": "lstm_forecasting",
        "model_path": model_path,
        "scaler_path": scaler_path,
        "metadata_path": metadata_path,
        "feature_columns": list(feature_columns),
        "seq_len": seq_len,
        "horizon": horizon,
        "best_val_loss": float(best_val_loss),
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "residual_threshold": residual_threshold,
    }


# ---------------------------------------------------------------------------
# Inference function
# ---------------------------------------------------------------------------


def predict_lstm_forecaster(
    df: pd.DataFrame,
    feature_columns: list[str],
    timestamp_column: str,
    model_path: str,
    scaler_path: str,
    metadata_path: str,
    include_residual_anomaly_signal: bool = False,
    device: str = "cpu",
) -> dict:
    """Run LSTM Forecasting inference.

    Returns the forecasting output contract (not an anomaly detection contract).
    If include_residual_anomaly_signal=True, also computes a residual-based
    anomaly signal that can be fed into the ensemble.
    """
    import joblib

    with open(metadata_path) as f:
        meta = json.load(f)

    seq_len = int(meta["seq_len"])
    horizon = int(meta["horizon"])
    feature_columns = meta.get("feature_columns", list(feature_columns))
    residual_threshold = meta.get("residual_threshold", None)

    model = LSTMForecaster.load(model_path, device=device)
    scaler: StandardScaler = joblib.load(scaler_path)

    # Validate feature alignment
    available = [c for c in feature_columns if c in df.columns]
    if len(available) < len(feature_columns):
        missing = [c for c in feature_columns if c not in df.columns]
        raise ValueError(f"Missing feature columns for forecasting: {missing}")

    scaled = scaler.transform(df[feature_columns].values)
    timestamps_raw = (
        df[timestamp_column].values if timestamp_column in df.columns else
        np.arange(len(df))
    )

    n = len(scaled)
    if n < seq_len + horizon:
        raise ValueError(
            f"Not enough rows for forecasting: need >= {seq_len+horizon}, got {n}."
        )

    # Build sequences and forecast
    X_all, y_true_all, ts_all = [], [], []
    for i in range(n - seq_len - horizon + 1):
        X_all.append(scaled[i:i + seq_len])
        y_true_all.append(scaled[i + seq_len:i + seq_len + horizon])
        ts_all.append(timestamps_raw[i + seq_len])  # timestamp at forecast start

    X_all = np.array(X_all, dtype=np.float32)
    y_true_all = np.array(y_true_all, dtype=np.float32)

    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X_all).to(device)
        preds = model(X_t).cpu().numpy()  # [n_seqs, horizon, n_features]

    # Inverse transform for readable values
    preds_flat = preds.reshape(-1, len(feature_columns))
    y_true_flat = y_true_all.reshape(-1, len(feature_columns))
    preds_inv = scaler.inverse_transform(preds_flat).reshape(preds.shape)
    y_true_inv = scaler.inverse_transform(y_true_flat).reshape(y_true_all.shape)

    # Build forecast records (one per sequence, first predicted step shown)
    forecasts = []
    for i, ts in enumerate(ts_all):
        for feat_idx, feat_name in enumerate(feature_columns):
            forecasts.append({
                "timestamp": str(ts),
                "sensor": feat_name,
                "actual": float(y_true_inv[i, 0, feat_idx]),
                "predicted": float(preds_inv[i, 0, feat_idx]),
                "residual": float(abs(y_true_inv[i, 0, feat_idx] - preds_inv[i, 0, feat_idx])),
            })

    # Metrics: MAE, RMSE, MAPE over all test sequences
    residuals_per_seq = np.sqrt(
        np.mean((y_true_all - preds) ** 2, axis=(1, 2))
    )
    # Inverse-scale for human-readable metrics
    mae = float(np.mean(np.abs(y_true_inv - preds_inv)))
    rmse = float(np.sqrt(np.mean((y_true_inv - preds_inv) ** 2)))
    # MAPE: only where actuals != 0
    nonzero = y_true_inv != 0
    mape = float(np.mean(np.abs((y_true_inv[nonzero] - preds_inv[nonzero]) / y_true_inv[nonzero]))) * 100 if nonzero.any() else None

    # Optional residual anomaly signal
    residual_signal = {
        "enabled": False,
        "timestamps": [],
        "scores": [],
        "flags": [],
        "threshold": residual_threshold,
    }
    if include_residual_anomaly_signal and residual_threshold is not None:
        flags_res = residuals_per_seq > residual_threshold
        residual_signal = {
            "enabled": True,
            "timestamps": [str(t) for t in ts_all],
            "scores": [float(r) for r in residuals_per_seq],
            "flags": [bool(f) for f in flags_res],
            "threshold": float(residual_threshold),
        }

    return {
        "algorithm": "lstm_forecasting",
        "feature_columns": list(feature_columns),
        "forecast_horizon": horizon,
        "n_sequences": len(ts_all),
        "forecasts": forecasts,
        "metrics": {
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
        },
        "residual_anomaly_signal": residual_signal,
    }
