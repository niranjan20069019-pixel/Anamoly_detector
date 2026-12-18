"""Anomaly assessment engine.

Classifies detected anomaly events into four explainable categories:

    NORMAL              - Normal sensor behaviour.
    WARNING             - Potential abnormal behaviour requiring attention.
    CRITICAL            - High-confidence or severe abnormal behaviour.
    SENSOR FAULT CANDIDATE - Potential sensor malfunction (constant readings,
                             stuck values, missing data, impossible readings).

A statistical anomaly alone does NOT imply a sensor fault. Classification uses
the ensemble score, model agreement, sensor-specific behaviour, duration,
persistence, and missing/constant-value checks. All thresholds are configurable.

This engine supports explanation but does not diagnose physical equipment
failure; that requires validated domain evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class AssessmentConfig:
    """Configuration for anomaly assessment classification."""

    # Ensemble score bands (0 to 1)
    warning_score: float = 0.40
    critical_score: float = 0.70

    # Model agreement thresholds
    warning_agreement: int = 1
    critical_agreement: int = 2

    # Sensor fault detection
    fault_constant_window: int = 10      # consecutive rows to check constancy
    fault_change_threshold: float = 1e-6 # max change to be considered "stuck"
    fault_missing_ratio: float = 0.5     # fraction of missing values to flag fault
    fault_min_duration: int = 5          # min consecutive fault rows to classify

    # Severity escalation
    critical_ensemble_score: float = 0.80
    critical_agreement: int = 3


@dataclass
class EventAssessment:
    """Assessment of a single anomaly event."""

    timestamp: str
    sensor: Optional[str]
    sensor_value: Optional[float]
    ensemble_score: float
    model_agreement: int
    category: str            # NORMAL / WARNING / CRITICAL / SENSOR FAULT CANDIDATE
    severity: str            # low / medium / high
    confidence: float        # 0 to 1
    responsible_models: list[str]
    explanation: str
    is_sensor_fault: bool


class AnomalyAssessmentEngine:
    """Classifies anomaly events with explainable rules."""

    def __init__(self, config: Optional[AssessmentConfig] = None):
        self.config = config or AssessmentConfig()

    # ------------------------------------------------------------------ classify
    def assess_events(
        self,
        timestamps: list[str],
        ensemble_scores: list[float],
        model_agreement: list[int],
        df: pd.DataFrame,
        feature_columns: list[str],
        responsible_models: Optional[dict[int, list[str]]] = None,
        timestamp_column: str = "timestamp",
    ) -> list[EventAssessment]:
        """Assess each anomaly row and return a list of EventAssessments."""
        n_rows = len(timestamps)
        assessments: list[EventAssessment] = []

        # Precompute per-sensor fault indicators.
        fault_indicators = self._compute_sensor_faults(
            df, feature_columns, timestamp_column
        )
        # Precompute per-sensor values and robust (median/MAD) statistics once;
        # recomputing them per row dominated assessment time on large datasets.
        col_stats: dict[str, tuple[np.ndarray, float, float]] = {}
        for col in feature_columns:
            if col not in df.columns:
                continue
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            median = float(np.median(finite)) if finite.size else 0.0
            mad = float(np.median(np.abs(finite - median))) if finite.size else 0.0
            if mad <= 0:
                mad = 1e-6
            col_stats[col] = (arr, median, mad)

        for i in range(n_rows):
            ts = timestamps[i]
            score = float(ensemble_scores[i])
            agreement = int(model_agreement[i])
            row_idx = i

            # Find the responsible sensor (the one most deviating, if available).
            sensor, sensor_value, explanation, is_fault = self._assess_row(
                df, row_idx, feature_columns, fault_indicators, score, agreement,
                col_stats,
            )

            # Determine category.
            category, severity, confidence = self._classify(
                score, agreement, is_fault
            )

            models = (responsible_models or {}).get(i, [])
            assessments.append(
                EventAssessment(
                    timestamp=str(ts),
                    sensor=sensor,
                    sensor_value=sensor_value,
                    ensemble_score=score,
                    model_agreement=agreement,
                    category=category,
                    severity=severity,
                    confidence=confidence,
                    responsible_models=list(models),
                    explanation=explanation,
                    is_sensor_fault=is_fault,
                )
            )

        return assessments

    # ------------------------------------------------------------------ helpers
    def _compute_sensor_faults(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str,
    ) -> dict[str, np.ndarray]:
        """Per-column fault indicator arrays (True where a fault is suspected)."""
        indicators: dict[str, np.ndarray] = {}
        n = len(df)

        for col in feature_columns:
            if col not in df.columns:
                continue
            series = df[col]
            is_missing = series.isna().to_numpy()
            fault = np.zeros(n, dtype=bool)

            # Constant / stuck check over a rolling window.
            if n >= self.config.fault_constant_window:
                rolling_std = (
                    series.rolling(window=self.config.fault_constant_window)
                    .std()
                    .to_numpy()
                )
                stuck = rolling_std < self.config.fault_change_threshold
                stuck[: self.config.fault_constant_window - 1] = False
                fault |= stuck

            # Persistent missing values.
            missing_ratio = pd.Series(is_missing).rolling(
                window=self.config.fault_constant_window, min_periods=1
            ).mean().to_numpy()
            fault |= missing_ratio >= self.config.fault_missing_ratio

            indicators[col] = fault

        return indicators

    def _assess_row(
        self,
        df: pd.DataFrame,
        row_idx: int,
        feature_columns: list[str],
        fault_indicators: dict[str, np.ndarray],
        score: float,
        agreement: int,
        col_stats: Optional[dict[str, tuple[np.ndarray, float, float]]] = None,
    ) -> tuple[Optional[str], Optional[float], str, bool]:
        """Assess a single row: pick the most relevant sensor and fault status."""
        col_stats = col_stats or {}
        best_sensor: Optional[str] = None
        best_value: Optional[float] = None
        best_deviation = -1.0
        is_fault = False
        parts: list[str] = []

        for col in feature_columns:
            if col not in df.columns:
                continue
            if col in col_stats:
                arr, median, mad = col_stats[col]
                if row_idx >= len(arr) or not np.isfinite(arr[row_idx]):
                    continue
                val = float(arr[row_idx])
            else:
                try:
                    val = float(df[col].iloc[row_idx])
                except (ValueError, TypeError):
                    continue

            row_fault = bool(fault_indicators.get(col, np.zeros(len(df)))[row_idx])
            if row_fault:
                is_fault = True
                parts.append(f"{col} stuck/missing")
                continue

            # Deviation proxy: how far the value is from the column median.
            if col in col_stats:
                deviation = abs(val - median) / mad
            else:
                series = df[col]
                median = float(series.median()) if series.notna().any() else 0.0
                mad = float(np.median(np.abs(series.to_numpy(dtype=np.float64) - median)))
                mad = mad if mad > 0 else 1e-6
                deviation = abs(val - median) / mad
            if deviation > best_deviation:
                best_deviation = deviation
                best_sensor = col
                best_value = val

        if is_fault:
            explanation = (
                f"Sensor fault candidate: {', '.join(parts) if parts else 'persistent abnormal behaviour'}"
            )
        elif best_sensor is not None:
            explanation = (
                f"{best_sensor} deviating (robust z-score ~{best_deviation:.1f}); "
                f"ensemble score {score:.2f}, model agreement {agreement}"
            )
        else:
            explanation = f"Ensemble anomaly (score {score:.2f}, agreement {agreement})"

        return best_sensor, best_value, explanation, is_fault

    def _classify(
        self,
        score: float,
        agreement: int,
        is_sensor_fault: bool,
    ) -> tuple[str, str, float]:
        """Return (category, severity, confidence)."""
        cfg = self.config

        if is_sensor_fault:
            # Sensor fault candidate: severity depends on persistence/score.
            if score >= cfg.critical_score:
                return "SENSOR FAULT CANDIDATE", "high", 0.85
            if score >= cfg.warning_score:
                return "SENSOR FAULT CANDIDATE", "medium", 0.70
            return "SENSOR FAULT CANDIDATE", "low", 0.60

        # Statistical anomaly classification.
        if score >= cfg.critical_ensemble_score and agreement >= cfg.critical_agreement:
            return "CRITICAL", "high", min(0.95, 0.75 + 0.2 * score)
        if score >= cfg.critical_score or agreement >= cfg.critical_agreement:
            return "CRITICAL", "medium", min(0.90, 0.65 + 0.25 * score)
        if score >= cfg.warning_score or agreement >= cfg.warning_agreement:
            return "WARNING", "medium", min(0.80, 0.55 + 0.25 * score)
        return "NORMAL", "low", 0.40 + 0.1 * score
