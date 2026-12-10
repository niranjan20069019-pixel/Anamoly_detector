"""Sliding window generation for time-series sequence modelling.

Responsibilities:
- Create fixed-length overlapping windows from scaled feature arrays.
- Map each window back to a timestamp (the final timestamp in the window).
- Support train/val/test splits with consistent window mapping.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class WindowResult:
    """Result of windowing operation."""

    windows: np.ndarray  # shape: [n_windows, window_size, n_features]
    end_indices: np.ndarray  # index of the final row in each window
    end_timestamps: np.ndarray  # timestamp at end of each window
    window_size: int
    stride: int
    n_features: int


def make_windows(
    values: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    window_size: int = 30,
    stride: int = 1,
) -> WindowResult:
    """Create sliding windows from a 2D array.

    Each window has shape [window_size, n_features]. A stride of 1 produces
    overlapping windows. Each window is mapped to the timestamp at its end
    (index end-1 in the original array).

    Args:
        values: 2D array of shape [n_rows, n_features].
        timestamps: Optional 1D array of timestamps, length n_rows.
        window_size: Number of rows per window (default 30).
        stride: Step between consecutive window starts (default 1).

    Returns:
        WindowResult containing windows, end indices, and end timestamps.

    Raises:
        ValueError: If values is not 2D, or window_size > n_rows.
    """
    if values.ndim != 2:
        raise ValueError(f"values must be 2D, got shape {values.shape}")

    n_rows, n_features = values.shape

    if window_size > n_rows:
        raise ValueError(
            f"window_size ({window_size}) cannot exceed number of rows ({n_rows})"
        )

    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    windows = []
    end_indices = []

    # end goes from window_size to n_rows (inclusive), stepping by stride
    # Window covers rows [end - window_size, end)
    for end in range(window_size, n_rows + 1, stride):
        windows.append(values[end - window_size:end])
        end_indices.append(end - 1)  # index of final row in window

    windows_array = np.asarray(windows, dtype=np.float32)
    end_indices_array = np.asarray(end_indices, dtype=np.int64)

    end_timestamps: Optional[np.ndarray] = None
    if timestamps is not None:
        timestamps_array = np.asarray(timestamps)
        end_timestamps = timestamps_array[end_indices_array]

    return WindowResult(
        windows=windows_array,
        end_indices=end_indices_array,
        end_timestamps=end_timestamps,
        window_size=window_size,
        stride=stride,
        n_features=n_features,
    )


def make_windows_from_dataframe(
    df: pd.DataFrame,
    feature_columns: list[str],
    timestamp_column: str = "timestamp",
    window_size: int = 30,
    stride: int = 1,
) -> WindowResult:
    """Create sliding windows directly from a DataFrame.

    Args:
        df: DataFrame sorted by timestamp ascending.
        feature_columns: Numeric feature column names.
        timestamp_column: Name of the timestamp column.
        window_size: Number of rows per window.
        stride: Step between consecutive window starts.

    Returns:
        WindowResult with windows and end timestamps.
    """
    values = df[feature_columns].values.astype(np.float32)
    timestamps = df[timestamp_column].values
    return make_windows(values, timestamps, window_size, stride)


def align_anomaly_flags_to_rows(
    window_flags: np.ndarray,
    end_indices: np.ndarray,
    n_rows: int,
) -> np.ndarray:
    """Map per-window anomaly flags back to individual row indices.

    Each window's flag is assigned to the row at its end index. Rows that
    are not the end of any window (the first window_size - 1 rows) are
    marked as False (no flag).

    Args:
        window_flags: 1D boolean array of length n_windows.
        end_indices: 1D array of row indices, length n_windows.
        n_rows: Total number of rows in the original data.

    Returns:
        1D boolean array of length n_rows.
    """
    row_flags = np.zeros(n_rows, dtype=bool)
    row_flags[end_indices] = window_flags
    return row_flags
