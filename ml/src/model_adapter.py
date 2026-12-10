"""Model integration point.

Defines the abstract interface every anomaly-detection model must implement
and a registry that maps model names to adapter classes.

To integrate a new model:
  1. Subclass ModelAdapter and implement train / predict / save / load.
  2. Register it with @register_model("my_model") (see EMPTY SPACE below).
  3. Reference it by name in MLService / the analysis pipeline (see
     ml_service.py and analysis_service.py).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class ModelTrainResult:
    """Result of training a model adapter."""

    algorithm: str
    model_path: str
    scaler_path: Optional[str] = None
    metadata_path: Optional[str] = None
    feature_columns: list[str] = field(default_factory=list)
    window_size: Optional[int] = None
    threshold: float = 0.0
    threshold_method: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class ModelPredictResult:
    """Result of running inference with a model adapter."""

    algorithm: str
    timestamps: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    flags: list[bool] = field(default_factory=list)
    threshold: float = 0.0
    window_size: Optional[int] = None
    n_windows: int = 0
    n_anomalies: int = 0
    inference_time_seconds: Optional[float] = None
    events: list[dict] = field(default_factory=list)


class ModelAdapter(ABC):
    """Abstract base class for anomaly detection models.

    All custom models must subclass this and implement the four abstract
    methods. Registered models become available by name through
    :data:`MODEL_REGISTRY`.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique model identifier used for registration and lookup."""

    @abstractmethod
    def train(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        **kwargs,
    ) -> ModelTrainResult:
        """Train the model and persist artifacts. Return a ModelTrainResult."""

    @abstractmethod
    def predict(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        **kwargs,
    ) -> ModelPredictResult:
        """Run inference and return a ModelPredictResult."""

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist model artifacts to ``path``."""

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> "ModelAdapter":
        """Load model artifacts from ``path`` and return an instance."""


MODEL_REGISTRY: dict[str, type[ModelAdapter]] = {}
"""Registry mapping model names to adapter classes."""


def register_model(name: str):
    """Decorator to register a model adapter class under ``name``.

    Usage::

        @register_model("my_custom_model")
        class MyCustomModel(ModelAdapter):
            ...
    """

    def decorator(cls: type[ModelAdapter]) -> type[ModelAdapter]:
        if not issubclass(cls, ModelAdapter):
            raise TypeError(f"{cls.__name__} must subclass ModelAdapter")
        MODEL_REGISTRY[name] = cls
        return cls

    return decorator


def get_model(name: str) -> type[ModelAdapter]:
    """Return the registered adapter class for ``name``."""
    if name not in MODEL_REGISTRY:
        raise KeyError(
            f"Model '{name}' not registered. Available: {list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[name]


def list_models() -> list[str]:
    """Return names of all registered models."""
    return list(MODEL_REGISTRY)


# =====================================================================
# EMPTY SPACE FOR MODEL INTEGRATION
# =====================================================================
# Register your custom models here. Example:
#
#     from ml.src.model_adapter import (
#         register_model, ModelAdapter,
#         ModelTrainResult, ModelPredictResult,
#     )
#
#     @register_model("my_custom_model")
#     class MyCustomModel(ModelAdapter):
#         @property
#         def name(self) -> str:
#             return "my_custom_model"
#
#         def train(self, df, feature_columns, timestamp_column="timestamp",
#                   **kwargs) -> ModelTrainResult:
#             ...  # your training logic here
#             return ModelTrainResult(...)
#
#         def predict(self, df, feature_columns, timestamp_column="timestamp",
#                     **kwargs) -> ModelPredictResult:
#             ...  # your inference logic here
#             return ModelPredictResult(...)
#
#         def save(self, path: str) -> None:
#             ...  # save artifacts to disk
#
#         @classmethod
#         def load(cls, path: str) -> "MyCustomModel":
#             ...  # load artifacts from disk
#
# ---------------------------------------------------------------------
# END OF EMPTY SPACE
# =====================================================================
