"""LSTM Autoencoder model for time-series anomaly detection.

Architecture:
  Input:       [batch, window_size, n_features]
  Encoder LSTM: n_features → hidden_size (processes sequence, returns final hidden state)
  Latent vector: final hidden state (latent_dim dimensions)
  Decoder input: latent vector repeated for window_size steps
  Decoder LSTM: hidden_size → n_features (reconstructs sequence)
  Output:      [batch, window_size, n_features]

The reconstruction error (MSE) per window serves as the anomaly score.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class LSTMConfig:
    """Configuration for the LSTM Autoencoder."""

    window_size: int = 30
    n_features: int = 5
    hidden_size: int = 64
    latent_dim: int = 32
    num_layers: int = 1
    dropout: float = 0.0
    learning_rate: float = 1e-3
    batch_size: int = 32
    epochs: int = 50
    early_stopping_patience: int = 5
    device: str = "cpu"


class LSTMAutoencoder(nn.Module):
    """LSTM Autoencoder for sequence reconstruction.

    The encoder compresses an input sequence into a latent vector.
    The decoder reconstructs the sequence from the latent vector.
    Reconstruction error (MSE) is used as the anomaly score.
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        latent_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.latent_dim = latent_dim
        self.num_layers = num_layers

        # Encoder LSTM: compress sequence into latent representation
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        # Project encoder final hidden state to latent dimension
        self.latent_projection = nn.Linear(hidden_size, latent_dim)

        # Project latent back to hidden size for decoder
        self.hidden_projection = nn.Linear(latent_dim, hidden_size)

        # Decoder LSTM: reconstruct sequence from latent vector
        self.decoder = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        # Project decoder output to feature dimension
        self.output_projection = nn.Linear(hidden_size, n_features)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input sequence to latent vector.

        Args:
            x: [batch, window_size, n_features]

        Returns:
            latent: [batch, latent_dim]
        """
        # encoder output: [batch, window_size, hidden_size]
        # (h_n, c_n): h_n is [num_layers, batch, hidden_size]
        _, (h_n, _) = self.encoder(x)

        # Use the final layer's hidden state: [batch, hidden_size]
        final_hidden = h_n[-1]

        # Project to latent: [batch, latent_dim]
        latent = self.latent_projection(final_hidden)
        return latent

    def decode(self, latent: torch.Tensor, window_size: int) -> torch.Tensor:
        """Decode latent vector into reconstructed sequence.

        Args:
            latent: [batch, latent_dim]
            window_size: Number of time steps to reconstruct.

        Returns:
            reconstructed: [batch, window_size, n_features]
        """
        batch_size = latent.size(0)

        # Project latent to hidden size: [batch, hidden_size]
        hidden_init = self.hidden_projection(latent)

        # Repeat latent for each time step: [batch, window_size, latent_dim]
        repeated = latent.unsqueeze(1).repeat(1, window_size, 1)

        # Initialize decoder hidden state from projected latent
        # [num_layers, batch, hidden_size]
        h0 = hidden_init.unsqueeze(0).repeat(self.num_layers, 1, 1)
        c0 = torch.zeros_like(h0)

        # Decode: [batch, window_size, hidden_size]
        decoder_output, _ = self.decoder(repeated, (h0, c0))

        # Project to features: [batch, window_size, n_features]
        reconstructed = self.output_projection(decoder_output)
        return reconstructed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: encode then decode.

        Args:
            x: [batch, window_size, n_features]

        Returns:
            reconstructed: [batch, window_size, n_features]
        """
        window_size = x.size(1)
        latent = self.encode(x)
        reconstructed = self.decode(latent, window_size)
        return reconstructed

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for forward pass (reconstruction)."""
        return self.forward(x)

    def save(self, path: str) -> None:
        """Save model weights and config to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "n_features": self.n_features,
                "hidden_size": self.hidden_size,
                "latent_dim": self.latent_dim,
                "num_layers": self.num_layers,
            },
            path,
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "LSTMAutoencoder":
        """Load model from disk."""
        checkpoint = torch.load(path, map_location=device)
        model = cls(
            n_features=checkpoint["n_features"],
            hidden_size=checkpoint["hidden_size"],
            latent_dim=checkpoint["latent_dim"],
            num_layers=checkpoint["num_layers"],
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        model.eval()
        return model


def reconstruction_error(
    original: np.ndarray,
    reconstructed: np.ndarray,
) -> np.ndarray:
    """Compute per-window MSE reconstruction error.

    Args:
        original: [n_windows, window_size, n_features]
        reconstructed: [n_windows, window_size, n_features]

    Returns:
        1D array of MSE scores, one per window.
    """
    mse = np.mean((original - reconstructed) ** 2, axis=(1, 2))
    return mse
