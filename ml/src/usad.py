"""USAD (Unsupervised Anomaly Detection on Multivariate Time Series).

Implements the USAD architecture from Audibert et al. (KDD 2020):

- One Encoder (E) compresses a sliding window into a latent vector.
- Two Decoders (D1, D2) reconstruct the window from the latent vector.
- Training occurs in two phases:
  1. Train E + D1 to minimise reconstruction error on normal windows (standard AE).
  2. Train E + D2 adversarially: D2 minimises reconstruction error while E
     attempts to maximise D2's error on "anomalous" reconstructions produced
     by D1(E(X)).
- Inference anomaly score:
    score = alpha * ||X - D1(E(X))|| + beta * ||X - D2(E(X))||
  averaged across the window and features.

Works on multivariate sliding windows like the LSTM Autoencoder.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


@dataclass
class USADConfig:
    """Configuration for the USAD model."""

    window_size: int = 30
    n_features: int = 5
    hidden_size: int = 64
    latent_dim: int = 32
    num_layers: int = 1
    dropout: float = 0.0
    learning_rate: float = 1e-3
    batch_size: int = 32
    epochs_phase1: int = 10
    epochs_phase2: int = 10
    alpha: float = 1.0
    beta: float = 1.0
    device: str = "cpu"


class _Encoder(nn.Module):
    """LSTM encoder: [batch, window, n_features] -> [batch, latent_dim]."""

    def __init__(self, n_features: int, hidden_size: int, latent_dim: int,
                 num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.latent_projection = nn.Linear(hidden_size, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        final_hidden = h_n[-1]  # [batch, hidden_size]
        return self.latent_projection(final_hidden)  # [batch, latent_dim]


class _Decoder(nn.Module):
    """LSTM decoder: [batch, latent_dim] -> [batch, window, n_features]."""

    def __init__(self, n_features: int, hidden_size: int, latent_dim: int,
                 num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.hidden_projection = nn.Linear(latent_dim, hidden_size)
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.output_projection = nn.Linear(hidden_size, n_features)

    def forward(self, latent: torch.Tensor, window_size: int) -> torch.Tensor:
        batch_size = latent.size(0)
        hidden_init = self.hidden_projection(latent)  # [batch, hidden_size]
        repeated = latent.unsqueeze(1).repeat(1, window_size, 1)  # [batch, window, latent]
        h0 = hidden_init.unsqueeze(0).repeat(self.lstm.num_layers, 1, 1)
        c0 = torch.zeros_like(h0)
        decoder_output, _ = self.lstm(repeated, (h0, c0))  # [batch, window, hidden]
        return self.output_projection(decoder_output)  # [batch, window, n_features]


class USAD(nn.Module):
    """USAD model: one encoder, two decoders."""

    def __init__(self, config: USADConfig):
        super().__init__()
        self.config = config
        self.encoder = _Encoder(
            config.n_features, config.hidden_size, config.latent_dim,
            config.num_layers, config.dropout,
        )
        self.decoder1 = _Decoder(
            config.n_features, config.hidden_size, config.latent_dim,
            config.num_layers, config.dropout,
        )
        self.decoder2 = _Decoder(
            config.n_features, config.hidden_size, config.latent_dim,
            config.num_layers, config.dropout,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode1(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder1(latent, self.config.window_size)

    def decode2(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decoder2(latent, self.config.window_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return reconstructions from D1 and D2."""
        latent = self.encode(x)
        return self.decode1(latent), self.decode2(latent)

    def reconstruct1(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode1(self.encode(x))

    def reconstruct2(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode2(self.encode(x))

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
        torch.save(
            {
                "state_dict": self.state_dict(),
                "config": {
                    "window_size": self.config.window_size,
                    "n_features": self.config.n_features,
                    "hidden_size": self.config.hidden_size,
                    "latent_dim": self.config.latent_dim,
                    "num_layers": self.config.num_layers,
                    "dropout": self.config.dropout,
                    "alpha": self.config.alpha,
                    "beta": self.config.beta,
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "USAD":
        checkpoint = torch.load(path, map_location=device)
        cfg_dict = checkpoint["config"]
        config = USADConfig(**cfg_dict)
        model = cls(config)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        model.eval()
        return model


def _mse_per_window(original: torch.Tensor, reconstructed: torch.Tensor) -> torch.Tensor:
    """Per-window MSE: [batch, window, features] -> [batch]."""
    return torch.mean((original - reconstructed) ** 2, dim=(1, 2))


def train_usad(
    train_windows: np.ndarray,
    val_windows: np.ndarray,
    feature_columns: list[str],
    config: USADConfig | None = None,
    artifact_dir: str = "ml/artifacts",
) -> dict:
    """Train USAD on normal windows and calibrate threshold on val windows.

    Returns a dict with artifact paths, threshold, and metadata.
    """
    if config is None:
        config = USADConfig()

    # Derive architecture dimensions from the actual data.
    config.n_features = len(feature_columns)
    config.window_size = int(train_windows.shape[1])

    device = torch.device(config.device)
    model = USAD(config).to(device)

    train_tensor = torch.tensor(train_windows, dtype=torch.float32).to(device)
    val_tensor = torch.tensor(val_windows, dtype=torch.float32).to(device)

    train_dataset = torch.utils.data.TensorDataset(train_tensor)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True
    )

    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    mse_fn = nn.MSELoss()

    # ------------------------------------------------------------------ Phase 1
    # Train E + D1 to reconstruct normal windows.
    model.train()
    for epoch in range(config.epochs_phase1):
        epoch_loss = 0.0
        for (batch_x,) in train_loader:
            optimizer.zero_grad()
            recon1, _ = model(batch_x)
            loss = mse_fn(recon1, batch_x)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if (epoch + 1) % max(1, config.epochs_phase1 // 10) == 0 or epoch == 0:
            print(
                f"USAD Phase1 Epoch {epoch+1}/{config.epochs_phase1} "
                f"loss={epoch_loss / max(1, len(train_loader)):.6f}"
            )

    # ------------------------------------------------------------------ Phase 2
    # Adversarial training of E + D2 (alternating updates for stability).
    #   Step A: update D2 (+E) to minimise reconstruction ||X - D2(E(X))||.
    #   Step B: update E adversarially to maximise D2's error on D1(E(X)).
    model.train()
    phase2_lr = config.learning_rate * 0.5
    opt = optim.Adam(model.parameters(), lr=phase2_lr)
    mse_fn = nn.MSELoss()

    for epoch in range(config.epochs_phase2):
        epoch_loss = 0.0
        for (batch_x,) in train_loader:
            # ---- Step A: D2 reconstruction ----
            opt.zero_grad()
            recon1, recon2 = model(batch_x)
            loss_d2 = mse_fn(recon2, batch_x)
            loss_d2.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()

            # ---- Step B: E adversarial (fool D2 on D1 reconstructions) ----
            opt.zero_grad()
            with torch.no_grad():
                fake = model.reconstruct1(batch_x)  # D1(E(X)), treated as "anomalous"
            latent_fake = model.encode(fake)
            recon_fake = model.decode2(latent_fake)
            loss_e = mse_fn(recon_fake, fake)  # E wants this HIGH -> minimise -loss_e
            (-loss_e).backward()
            # Only the encoder should move on the adversarial step; freeze decoders.
            for name, p in model.named_parameters():
                if "decoder1" in name or "decoder2" in name:
                    p.grad = None
            torch.nn.utils.clip_grad_norm_(model.encoder.parameters(), max_norm=5.0)
            opt.step()

            epoch_loss += loss_d2.item() + loss_e.item()
        if (epoch + 1) % max(1, config.epochs_phase2 // 10) == 0 or epoch == 0:
            print(
                f"USAD Phase2 Epoch {epoch+1}/{config.epochs_phase2} "
                f"loss={epoch_loss / max(1, len(train_loader)):.6f}"
            )

    # ------------------------------------------------------------------ Threshold calibration
    model.eval()
    with torch.no_grad():
        val_recon1, val_recon2 = model(val_tensor)
        val_scores = (
            config.alpha * _mse_per_window(val_tensor, val_recon1)
            + config.beta * _mse_per_window(val_tensor, val_recon2)
        ).cpu().numpy()

    from ml.src.threshold import calibrate_threshold
    threshold, threshold_method = calibrate_threshold(val_scores, percentile=99.0)

    # ------------------------------------------------------------------ Save artifacts
    os.makedirs(artifact_dir, exist_ok=True)
    model_path = os.path.join(artifact_dir, "usad_model.pth")
    metadata_path = os.path.join(artifact_dir, "usad_metadata.json")
    model.save(model_path)

    import json
    metadata = {
        "model_name": "usad",
        "feature_columns": list(feature_columns),
        "window_size": config.window_size,
        "hidden_size": config.hidden_size,
        "latent_dim": config.latent_dim,
        "num_layers": config.num_layers,
        "dropout": config.dropout,
        "alpha": config.alpha,
        "beta": config.beta,
        "threshold": float(threshold),
        "threshold_method": threshold_method,
        "epochs_phase1": config.epochs_phase1,
        "epochs_phase2": config.epochs_phase2,
        "device": config.device,
        "n_val_windows": int(len(val_windows)),
    }
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nUSAD training complete.")
    print(f"  Model saved to: {model_path}")
    print(f"  Metadata saved to: {metadata_path}")
    print(f"  Threshold: {threshold:.6f} ({threshold_method})")

    return {
        "algorithm": "usad",
        "model_path": model_path,
        "metadata_path": metadata_path,
        "feature_columns": list(feature_columns),
        "window_size": config.window_size,
        "threshold": float(threshold),
        "threshold_method": threshold_method,
        "metadata": metadata,
    }


def predict_usad(
    model_path: str,
    metadata_path: str,
    df_windows: np.ndarray,
    end_timestamps: np.ndarray,
    device: str = "cpu",
) -> dict:
    """Run USAD inference on windowed data.

    Returns per-window scores, flags, and timestamp-aligned results.
    """
    import json

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    config = USADConfig(
        window_size=metadata["window_size"],
        n_features=len(metadata["feature_columns"]),
        hidden_size=metadata["hidden_size"],
        latent_dim=metadata["latent_dim"],
        num_layers=metadata["num_layers"],
        dropout=metadata.get("dropout", 0.0),
        alpha=metadata.get("alpha", 1.0),
        beta=metadata.get("beta", 1.0),
        device=device,
    )
    model = USAD.load(model_path, device=device)
    threshold = float(metadata["threshold"])

    windows_tensor = torch.tensor(df_windows, dtype=torch.float32).to(device)
    model.eval()
    with torch.no_grad():
        recon1, recon2 = model(windows_tensor)
        scores = (
            config.alpha * _mse_per_window(windows_tensor, recon1)
            + config.beta * _mse_per_window(windows_tensor, recon2)
        ).cpu().numpy()

    flags = scores > threshold

    events = []
    for i, flag in enumerate(flags):
        if flag:
            events.append(
                {
                    "timestamp": str(end_timestamps[i]),
                    "anomaly_score": float(scores[i]),
                    "threshold": float(threshold),
                }
            )

    return {
        "algorithm": "usad",
        "timestamps": [str(t) for t in end_timestamps],
        "scores": [float(s) for s in scores],
        "flags": [bool(f) for f in flags],
        "threshold": threshold,
        "window_size": config.window_size,
        "n_windows": len(df_windows),
        "n_anomalies": int(flags.sum()),
        "events": events,
        "feature_columns": metadata["feature_columns"],
    }
