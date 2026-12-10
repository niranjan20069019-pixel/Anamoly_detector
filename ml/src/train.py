"""Training loop for the LSTM Autoencoder.

Responsibilities:
- Create DataLoader from windowed training data.
- Train with MSE reconstruction loss.
- Monitor validation loss with early stopping.
- Save model weights, scaler, feature schema, window size, and threshold.
- Log training history.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.src.model import LSTMConfig, LSTMAutoencoder, reconstruction_error
from ml.src.preprocessing import PreprocessingResult
from ml.src.threshold import calibrate_threshold
from ml.src.windowing import make_windows


@dataclass
class TrainResult:
    """Result of training the LSTM Autoencoder."""

    model: LSTMAutoencoder
    config: LSTMConfig
    train_loss_history: list[float]
    val_loss_history: list[float]
    best_val_loss: float
    threshold: float
    threshold_method: str
    feature_columns: list[str]
    window_size: int
    artifact_dir: str
    model_path: str
    scaler_path: str
    metadata_path: str


class AnomalyDataset(TensorDataset):
    """TensorDataset wrapper for windowed anomaly detection data."""

    def __init__(self, windows: np.ndarray):
        super().__init__(torch.tensor(windows, dtype=torch.float32))


def train_lstm_autoencoder(
    train_windows: np.ndarray,
    val_windows: np.ndarray,
    feature_columns: list[str],
    config: Optional[LSTMConfig] = None,
    artifact_dir: str = "ml/artifacts",
) -> TrainResult:
    """Train the LSTM Autoencoder on normal training windows.

    Args:
        train_windows: [n_train_windows, window_size, n_features] normal training windows.
        val_windows: [n_val_windows, window_size, n_features] validation windows.
        feature_columns: List of feature column names.
        config: Training configuration (uses defaults if None).
        artifact_dir: Directory to save model artifacts.

    Returns:
        TrainResult with trained model, histories, threshold, and artifact paths.
    """
    if config is None:
        config = LSTMConfig(
            window_size=train_windows.shape[1],
            n_features=train_windows.shape[2],
        )

    device = torch.device(config.device)
    model = LSTMAutoencoder(
        n_features=config.n_features,
        hidden_size=config.hidden_size,
        latent_dim=config.latent_dim,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)

    # Create DataLoaders
    train_dataset = AnomalyDataset(train_windows)
    val_dataset = AnomalyDataset(val_windows)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    # Training loop with early stopping
    train_loss_history: list[float] = []
    val_loss_history: list[float] = []
    best_val_loss = math.inf
    best_state = None
    patience_counter = 0

    for epoch in range(config.epochs):
        # --- Training ---
        model.train()
        train_losses = []
        for batch in train_loader:
            x = batch[0].to(device)
            optimizer.zero_grad()
            reconstructed = model(x)
            loss = criterion(reconstructed, x)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        avg_train_loss = sum(train_losses) / len(train_losses)
        train_loss_history.append(avg_train_loss)

        # --- Validation ---
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(device)
                reconstructed = model(x)
                loss = criterion(reconstructed, x)
                val_losses.append(loss.item())

        avg_val_loss = sum(val_losses) / len(val_losses)
        val_loss_history.append(avg_val_loss)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"Epoch {epoch+1}/{config.epochs} - "
                f"train_loss: {avg_train_loss:.6f}, val_loss: {avg_val_loss:.6f}"
            )

        # --- Early stopping ---
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.early_stopping_patience:
                print(
                    f"Early stopping at epoch {epoch+1} "
                    f"(best val_loss: {best_val_loss:.6f})"
                )
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # --- Calibrate threshold on validation reconstruction errors ---
    model.to(device)
    val_recon_errors = []
    with torch.no_grad():
        for i in range(0, len(val_windows), config.batch_size):
            batch = val_windows[i : i + config.batch_size]
            x = torch.tensor(batch, dtype=torch.float32).to(device)
            reconstructed = model(x)
            errors = reconstruction_error(
                batch, reconstructed.cpu().numpy()
            )
            val_recon_errors.extend(errors.tolist())

    val_recon_errors = np.array(val_recon_errors)
    threshold, threshold_method = calibrate_threshold(val_recon_errors)

    # --- Save artifacts ---
    os.makedirs(artifact_dir, exist_ok=True)
    model_path = os.path.join(artifact_dir, "lstm_autoencoder.pt")
    scaler_path = os.path.join(artifact_dir, "scaler.joblib")
    metadata_path = os.path.join(artifact_dir, "metadata.json")

    model.save(model_path)

    metadata = {
        "model_name": "lstm_autoencoder",
        "feature_columns": feature_columns,
        "window_size": config.window_size,
        "hidden_size": config.hidden_size,
        "latent_dim": config.latent_dim,
        "num_layers": config.num_layers,
        "threshold": float(threshold),
        "threshold_method": threshold_method,
        "best_val_loss": float(best_val_loss),
        "train_loss_history": train_loss_history,
        "val_loss_history": val_loss_history,
        "epochs_trained": len(train_loss_history),
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nTraining complete.")
    print(f"  Model saved to: {model_path}")
    print(f"  Metadata saved to: {metadata_path}")
    print(f"  Threshold: {threshold:.6f} ({threshold_method})")
    print(f"  Best val loss: {best_val_loss:.6f}")

    return TrainResult(
        model=model,
        config=config,
        train_loss_history=train_loss_history,
        val_loss_history=val_loss_history,
        best_val_loss=best_val_loss,
        threshold=threshold,
        threshold_method=threshold_method,
        feature_columns=feature_columns,
        window_size=config.window_size,
        artifact_dir=artifact_dir,
        model_path=model_path,
        scaler_path=scaler_path,
        metadata_path=metadata_path,
    )


def train_from_preprocessing(
    preprocessing_result: PreprocessingResult,
    config: Optional[LSTMConfig] = None,
    artifact_dir: str = "ml/artifacts",
    val_normal_mask: Optional[np.ndarray] = None,
) -> TrainResult:
    """Train the LSTM Autoencoder from a PreprocessingResult.

    Uses training windows from the train split and validation windows from
    the val split. If val_normal_mask is provided, only normal validation
    windows are used for threshold calibration.

    Args:
        preprocessing_result: Result from preprocessing pipeline.
        config: Training configuration.
        artifact_dir: Directory to save artifacts.
        val_normal_mask: Optional boolean mask for normal validation windows.

    Returns:
        TrainResult.
    """
    from ml.src.windowing import make_windows

    # Create windows from scaled data
    train_result = make_windows(
        preprocessing_result.train_scaled,
        window_size=config.window_size if config else 30,
        stride=1,
    )
    val_result = make_windows(
        preprocessing_result.val_scaled,
        window_size=config.window_size if config else 30,
        stride=1,
    )

    # If val_normal_mask provided, filter validation to normal-only
    val_windows = val_result.windows
    if val_normal_mask is not None:
        # The mask aligns with end indices; use it to filter windows
        val_windows = val_windows[val_normal_mask[: len(val_windows)]]

    return train_lstm_autoencoder(
        train_windows=train_result.windows,
        val_windows=val_windows,
        feature_columns=preprocessing_result.feature_columns,
        config=config,
        artifact_dir=artifact_dir,
    )
