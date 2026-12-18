"""Ensemble decision engine.

Combines predictions from the four anomaly detection models (robust_zscore,
isolation_forest, lstm_autoencoder, usad) into a single normalised anomaly
score and final classification.

Each model is expected to return a dict with at least:
    {
        "timestamps": list[str],
        "scores": list[float],      # raw anomaly scores (higher = more anomalous)
        "flags": list[bool],        # binary anomaly flags
        "threshold": float,         # model-specific threshold
        "n_anomalies": int,
        "algorithm": str,
    }

The engine:
  1. Normalises each model's raw scores to [0, 1] (min-max per model).
  2. Computes model agreement (how many models flag a row).
  3. Computes a weighted anomaly score using configurable model weights.
  4. Calibrates a final ensemble threshold from validation scores.
  5. Produces a final binary anomaly classification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


DEFAULT_WEIGHTS = {
    "robust_zscore": 0.20,
    "isolation_forest": 0.20,
    "lstm_autoencoder": 0.30,
    "usad": 0.30,
}


@dataclass
class ModelPrediction:
    """Normalised representation of a single model's output."""

    algorithm: str
    timestamps: list[str]
    scores: list[float]        # raw scores (higher = more anomalous)
    flags: list[bool]
    threshold: float
    n_anomalies: int
    normalized_scores: list[float] = field(default_factory=list)


@dataclass
class EnsembleResult:
    """Result of ensemble detection."""

    timestamps: list[str]
    model_predictions: dict[str, ModelPrediction]
    normalized_scores: dict[str, list[float]]   # algorithm -> [0,1] scores
    agreement: list[int]                        # per-row count of models flagging
    weighted_scores: list[float]                # per-row ensemble score in [0,1]
    flags: list[bool]                           # final ensemble anomaly flags
    threshold: float
    n_anomalies: int
    weights: dict[str, float]
    details: dict


def _minmax_normalise(scores: np.ndarray) -> np.ndarray:
    """Normalise scores to [0, 1] using min-max. Constant array -> zeros."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return scores.copy()
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    if s_max - s_min < 1e-12:
        return np.zeros_like(scores)
    return (scores - s_min) / (s_max - s_min)


def _percentile_normalise(scores: np.ndarray) -> np.ndarray:
    """Normalise using rank percentile (robust to outliers)."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return scores.copy()
    order = np.argsort(np.argsort(scores))  # rank of each element
    return order.astype(np.float64) / max(1, scores.size - 1)


def calibrate_ensemble_threshold(
    normal_scores: np.ndarray,
    percentile: float = 95.0,
) -> tuple[float, str]:
    """Calibrate ensemble threshold from normal validation ensemble scores."""
    normal_scores = np.asarray(normal_scores, dtype=np.float64)
    if len(normal_scores) == 0:
        return 0.5, "empty"
    threshold = float(np.percentile(normal_scores, percentile))
    return threshold, f"percentile_{percentile}"


class EnsembleEngine:
    """Combines multiple model predictions into an ensemble anomaly score."""

    def __init__(
        self,
        weights: Optional[dict[str, float]] = None,
        normalisation: str = "minmax",   # "minmax" or "percentile"
        agreement_min: int = 1,           # min models that must flag for anomaly
    ):
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.normalisation = normalisation
        self.agreement_min = agreement_min
        self.threshold: float = 0.5
        self.threshold_method: str = "default"
        self._fitted: bool = False

    # ------------------------------------------------------------------ align
    @staticmethod
    def _align_predictions(
        model_predictions: dict[str, ModelPrediction],
    ) -> dict[str, ModelPrediction]:
        """Trim all predictions to the shortest common length.

        Window-aligned models (LSTM/USAD) produce fewer outputs than
        row-aligned models (robust z-score / Isolation Forest). Trimming from
        the front keeps the remaining timestamps aligned to window end indices.
        """
        min_len = min(len(pred.timestamps) for pred in model_predictions.values())
        aligned: dict[str, ModelPrediction] = {}
        for alg, pred in model_predictions.items():
            n = len(pred.timestamps)
            if n > min_len:
                drop = n - min_len
                aligned[alg] = ModelPrediction(
                    algorithm=pred.algorithm,
                    timestamps=pred.timestamps[drop:],
                    scores=pred.scores[drop:],
                    flags=pred.flags[drop:],
                    threshold=pred.threshold,
                    n_anomalies=int(np.sum(pred.flags[drop:])),
                )
            else:
                aligned[alg] = pred
        return aligned

    # ------------------------------------------------------------------ fit
    def fit_threshold(
        self,
        normal_model_predictions: dict[str, ModelPrediction],
        percentile: float = 95.0,
    ) -> tuple[float, str]:
        """Calibrate the ensemble threshold from normal validation data."""
        weighted = self._compute_weighted_scores(normal_model_predictions)
        self.threshold, self.threshold_method = calibrate_ensemble_threshold(
            weighted, percentile=percentile
        )
        self._fitted = True
        return self.threshold, self.threshold_method

    # ------------------------------------------------------------------ predict
    def predict(
        self,
        model_predictions: dict[str, ModelPrediction],
    ) -> EnsembleResult:
        """Produce the ensemble result from per-model predictions."""
        if not model_predictions:
            raise ValueError("No model predictions provided.")
        model_predictions = self._align_predictions(model_predictions)

        # Recompute first_alg / n_rows after alignment.
        first_alg = next(iter(model_predictions))
        timestamps = model_predictions[first_alg].timestamps
        n_rows = len(timestamps)

        # Normalise each model's scores.
        normalized: dict[str, list[float]] = {}
        for alg, pred in model_predictions.items():
            scores = np.asarray(pred.scores, dtype=np.float64)
            if self.normalisation == "percentile":
                norm = _percentile_normalise(scores)
            else:
                norm = _minmax_normalise(scores)
            normalized[alg] = [float(v) for v in norm]
            pred.normalized_scores = normalized[alg]

        # Model agreement per row.
        agreement = np.zeros(n_rows, dtype=int)
        for alg, pred in model_predictions.items():
            flags = np.asarray(pred.flags, dtype=bool)
            agreement += flags.astype(int)

        # Weighted ensemble score (renormalise weights across available models).
        available_algs = list(model_predictions.keys())
        total_weight = sum(self.weights.get(a, 0.0) for a in available_algs)
        if total_weight <= 0:
            total_weight = 1.0

        weighted_scores = np.zeros(n_rows, dtype=np.float64)
        for alg in available_algs:
            w = self.weights.get(alg, 0.0) / total_weight
            norm_scores = np.asarray(normalized[alg], dtype=np.float64)
            weighted_scores += w * norm_scores

        # Final classification: weighted score above threshold OR agreement
        # meets the minimum agreement threshold.
        flags = (weighted_scores > self.threshold) & (agreement >= self.agreement_min)
        # Also treat unanimous high agreement as anomaly even if score near threshold.
        flags = flags | (agreement >= len(available_algs))

        details = {
            "normalisation": self.normalisation,
            "agreement_min": self.agreement_min,
            "total_weight": total_weight,
            "n_models": len(available_algs),
            "n_available": len(available_algs),
        }

        model_objs = {
            alg: ModelPrediction(
                algorithm=pred.algorithm,
                timestamps=pred.timestamps,
                scores=pred.scores,
                flags=pred.flags,
                threshold=pred.threshold,
                n_anomalies=pred.n_anomalies,
                normalized_scores=normalized[alg],
            )
            for alg, pred in model_predictions.items()
        }

        return EnsembleResult(
            timestamps=timestamps,
            model_predictions=model_objs,
            normalized_scores=normalized,
            agreement=[int(a) for a in agreement],
            weighted_scores=[float(s) for s in weighted_scores],
            flags=[bool(f) for f in flags],
            threshold=float(self.threshold),
            n_anomalies=int(flags.sum()),
            weights={a: self.weights.get(a, 0.0) for a in available_algs},
            details=details,
        )

    def _compute_weighted_scores(
        self,
        model_predictions: dict[str, ModelPrediction],
    ) -> np.ndarray:
        """Compute weighted scores (unthresholded) for threshold calibration."""
        if not model_predictions:
            return np.zeros(0)
        model_predictions = self._align_predictions(model_predictions)
        first_alg = next(iter(model_predictions))
        n_rows = len(model_predictions[first_alg].timestamps)

        available_algs = list(model_predictions.keys())
        total_weight = sum(self.weights.get(a, 0.0) for a in available_algs)
        if total_weight <= 0:
            total_weight = 1.0

        weighted = np.zeros(n_rows, dtype=np.float64)
        for alg in available_algs:
            w = self.weights.get(alg, 0.0) / total_weight
            pred = model_predictions[alg]
            scores = np.asarray(pred.scores, dtype=np.float64)
            if self.normalisation == "percentile":
                norm = _percentile_normalise(scores)
            else:
                norm = _minmax_normalise(scores)
            weighted += w * norm
        return weighted
