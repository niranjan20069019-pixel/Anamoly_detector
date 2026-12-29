"""Rule-based, data-driven anomaly explanation engine.

Generates explanations for detected anomalies purely from the observed
time-series data. No external LLM/API is required and no API key is used.
All reasoning is derived from statistical properties of the sensor readings
surrounding each anomaly.

The engine classifies the anomaly pattern (sudden spike, sudden drop, gradual
drift, sustained abnormal value, unexpected fluctuation, unusual rate of
change, inconsistency with correlated sensors, possible sensor malfunction)
and produces a structured, operator-readable explanation that clearly
distinguishes observed behaviour from possible (unverified) root causes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd


@dataclass
class AnomalyExplanation:
    """Structured explanation for a single detected anomaly."""

    pattern: str
    pattern_confidence: float
    observed: str = ""
    abnormal: str = ""
    difference: str = ""
    statistical_evidence: str = ""
    possible_reasons: str = ""
    investigate_sensors: list[str] = field(default_factory=list)
    additional_evidence: str = ""
    recommendations: list[str] = field(default_factory=list)
    affected_sensor: Optional[str] = None
    observed_value: Optional[float] = None
    baseline_value: Optional[float] = None
    deviation: Optional[float] = None
    direction: Optional[str] = None  # "high" | "low" | "mixed" | None
    narrative: str = ""


class AnomalyExplanationEngine:
    """Produces data-driven explanations for anomaly events."""

    # How many rows on either side of an anomaly form the "surrounding"
    # baseline window.
    baseline_window: int = 12

    # Multipliers for spike/drop detection relative to local spread.
    spike_multiplier: float = 2.5
    drop_multiplier: float = 2.5
    rate_multiplier: float = 3.0

    def __init__(
        self,
        baseline_window: int = 12,
        spike_multiplier: float = 2.5,
        drop_multiplier: float = 2.5,
        rate_multiplier: float = 3.0,
    ) -> None:
        self.baseline_window = baseline_window
        self.spike_multiplier = spike_multiplier
        self.drop_multiplier = drop_multiplier
        self.rate_multiplier = rate_multiplier

    # ------------------------------------------------------------------ entry
    def explain_event(
        self,
        event: dict[str, Any],
        df: pd.DataFrame,
        feature_columns: list[str],
        timestamp_column: str = "timestamp",
        row_idx: Optional[int] = None,
        sibling_events: Optional[list[dict[str, Any]]] = None,
    ) -> AnomalyExplanation:
        """Build a structured, data-driven explanation for one anomaly.

        Parameters
        ----------
        event:
            Anomaly event dict with keys like timestamp, anomaly_score,
            threshold, severity, category, sensor, feature_values.
        df:
            Full scoring dataframe used by the model run.
        feature_columns:
            Sensor / variable columns.
        timestamp_column:
            Name of the timestamp column.
        row_idx:
            Position of the anomaly row within ``df``. If omitted, the row is
            located by matching ``event["timestamp"]``.
        sibling_events:
            Other anomaly events for the same run (used to detect clustering).
        """
        sibling_events = sibling_events or []

        # --- locate the anomaly row -------------------------------------
        idx = self._locate_row(df, timestamp_column, event, row_idx)
        if idx is None:
            return self._fallback_explanation(event)

        affected_sensor = event.get("sensor")
        feature_values = event.get("feature_values") or {}

        # Determine the affected sensor and its value if not already set.
        if not affected_sensor and feature_columns:
            affected_sensor, _ = self._pick_deviating_sensor(
                df, idx, feature_columns, feature_values
            )
        observed_value = self._coerce(
            feature_values.get(affected_sensor) if affected_sensor else None
        )

        # --- baseline statistics from surrounding window ----------------
        baseline = self._baseline_stats(
            df, idx, affected_sensor, feature_columns, timestamp_column
        )

        # --- pattern classification -------------------------------------
        pattern = self._classify_pattern(
            event, df, idx, affected_sensor, observed_value, baseline,
            feature_columns, feature_values, sibling_events,
        )

        # --- narrative sections -----------------------------------------
        observed_txt = self._write_observed(
            event, affected_sensor, observed_value, baseline, pattern
        )
        abnormal_txt = self._write_abnormal(
            event, affected_sensor, observed_value, baseline, pattern
        )
        difference_txt = self._write_difference(
            event, affected_sensor, observed_value, baseline, pattern
        )
        evidence_txt = self._write_statistical_evidence(
            event, affected_sensor, observed_value, baseline, pattern
        )
        reasons_txt = self._write_possible_reasons(
            event, affected_sensor, observed_value, baseline, pattern,
            feature_columns,
        )
        investigate = self._investigate_sensors(
            affected_sensor, pattern, feature_columns, feature_values
        )
        additional_txt = self._write_additional_evidence(
            event, affected_sensor, pattern, baseline
        )
        recommendations = self._recommendations(
            event, affected_sensor, pattern, baseline
        )

        narrative = (
            f"Pattern: {pattern.pattern}\n"
            f"Observed behaviour: {observed_txt}\n"
            f"What makes this abnormal: {abnormal_txt}\n"
            f"How it differs from surrounding behaviour: {difference_txt}\n"
            f"Statistical evidence: {evidence_txt}\n"
            f"Possible technical reasons: {reasons_txt}\n"
            f"Sensors to investigate: {', '.join(investigate) if investigate else 'the affected sensor only'}\n"
            f"Additional evidence needed: {additional_txt}\n"
            f"Recommended actions: {'; '.join(recommendations)}"
        )

        return AnomalyExplanation(
            pattern=pattern.pattern,
            pattern_confidence=pattern.pattern_confidence,
            observed=observed_txt,
            abnormal=abnormal_txt,
            difference=difference_txt,
            statistical_evidence=evidence_txt,
            possible_reasons=reasons_txt,
            investigate_sensors=investigate,
            additional_evidence=additional_txt,
            recommendations=recommendations,
            affected_sensor=affected_sensor,
            observed_value=observed_value,
            baseline_value=baseline.get("median"),
            deviation=baseline.get("deviation"),
            direction=pattern.direction,
            narrative=narrative,
        )

    # ------------------------------------------------------------------ helpers
    def _locate_row(
        self,
        df: pd.DataFrame,
        timestamp_column: str,
        event: dict[str, Any],
        row_idx: Optional[int],
    ) -> Optional[int]:
        if row_idx is not None and 0 <= row_idx < len(df):
            return int(row_idx)
        ts = event.get("timestamp")
        if ts is None or timestamp_column not in df.columns:
            return None
        try:
            target = pd.to_datetime(ts)
            col = pd.to_datetime(df[timestamp_column], errors="coerce")
            matches = col.index[col == target]
            if len(matches):
                return int(matches[0])
            # Fallback: nearest timestamp.
            diffs = (col - target).abs()
            return int(diffs.idxmin())
        except Exception:
            return None

    def _pick_deviating_sensor(
        self,
        df: pd.DataFrame,
        idx: int,
        feature_columns: list[str],
        feature_values: dict[str, Any],
    ) -> tuple[Optional[str], Optional[float]]:
        best_sensor: Optional[str] = None
        best_deviation = -1.0
        best_value: Optional[float] = None
        for col in feature_columns:
            if col not in df.columns:
                continue
            try:
                val = float(feature_values.get(col, df[col].iloc[idx]))
            except (ValueError, TypeError):
                continue
            series = pd.to_numeric(df[col], errors="coerce")
            finite = series.dropna()
            if finite.empty:
                continue
            median = float(finite.median())
            mad = float(np.median(np.abs(finite - median))) or 1e-6
            deviation = abs(val - median) / mad
            if deviation > best_deviation:
                best_deviation = deviation
                best_sensor = col
                best_value = val
        return best_sensor, best_value

    def _baseline_stats(
        self,
        df: pd.DataFrame,
        idx: int,
        affected_sensor: Optional[str],
        feature_columns: list[str],
        timestamp_column: str,
    ) -> dict[str, Any]:
        stats: dict[str, Any] = {
            "median": None, "mean": None, "std": None,
            "min": None, "max": None, "deviation": None,
            "n_baseline": 0, "prev": None, "next": None,
            "typical_step": None, "pre_slope": None,
        }
        if affected_sensor and affected_sensor in df.columns:
            series = pd.to_numeric(df[affected_sensor], errors="coerce")
            start = max(0, idx - self.baseline_window)
            end = min(len(df), idx + self.baseline_window + 1)
            window = series.iloc[start:end].dropna()
            baseline_vals = [v for i, v in enumerate(window) if start + i != idx]
            if baseline_vals:
                arr = np.asarray(baseline_vals, dtype=np.float64)
                stats["median"] = float(np.median(arr))
                stats["mean"] = float(arr.mean())
                stats["std"] = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
                stats["min"] = float(arr.min())
                stats["max"] = float(arr.max())
                stats["n_baseline"] = int(arr.size)
            cur = series.iloc[idx] if idx < len(series) else np.nan
            if pd.notna(cur) and stats["median"] is not None and stats["std"]:
                stats["deviation"] = abs(float(cur) - stats["median"]) / stats["std"]
            # Previous / next values and typical step.
            if idx > 0:
                stats["prev"] = self._coerce(series.iloc[idx - 1])
            if idx < len(series) - 1:
                stats["next"] = self._coerce(series.iloc[idx + 1])
            steps = []
            for i in range(start, min(end - 1, len(series) - 1)):
                a, b = series.iloc[i], series.iloc[i + 1]
                if pd.notna(a) and pd.notna(b):
                    steps.append(abs(float(b) - float(a)))
            if steps:
                stats["typical_step"] = float(np.median(steps))
            # Pre-anomaly trend slope (rows before the anomaly).
            pre_start = max(0, idx - self.baseline_window)
            pre_vals = series.iloc[pre_start:idx].dropna()
            if len(pre_vals) >= 3:
                x = np.arange(len(pre_vals), dtype=np.float64)
                y = pre_vals.to_numpy(dtype=np.float64)
                try:
                    slope = float(np.polyfit(x, y, 1)[0])
                    stats["pre_slope"] = slope
                except Exception:
                    stats["pre_slope"] = 0.0

        # Correlated sensors for cross-sensor consistency checks.
        stats["correlated_normal"] = []
        stats["correlated_deviating"] = []
        if affected_sensor and affected_sensor in df.columns and len(feature_columns) > 1:
            try:
                sub = df[feature_columns].apply(pd.to_numeric, errors="coerce")
                corr = sub.corr(numeric_only=True)[affected_sensor].dropna()
                corr = corr.drop(labels=[affected_sensor], errors="ignore")
                top = corr.sort_values(ascending=False).head(3)
                for other, c in top.items():
                    if pd.isna(c):
                        continue
                    o_series = pd.to_numeric(df[other], errors="coerce")
                    o_val = self._coerce(o_series.iloc[idx]) if idx < len(o_series) else None
                    o_start = max(0, idx - self.baseline_window)
                    o_end = min(len(df), idx + self.baseline_window + 1)
                    o_base = o_series.iloc[o_start:o_end].dropna()
                    o_base = [v for i, v in enumerate(o_base) if o_start + i != idx]
                    if o_base and o_val is not None:
                        o_arr = np.asarray(o_base, dtype=np.float64)
                        o_med = float(np.median(o_arr))
                        o_std = float(o_arr.std(ddof=1)) if o_arr.size > 1 else 0.0
                        if o_std > 0 and abs(o_val - o_med) > self.spike_multiplier * o_std:
                            stats["correlated_deviating"].append(other)
                        else:
                            stats["correlated_normal"].append(other)
            except Exception:
                pass
        return stats

    @staticmethod
    def _coerce(value: Any) -> Optional[float]:
        try:
            if value is None:
                return None
            f = float(value)
            if np.isnan(f):
                return None
            return f
        except (TypeError, ValueError):
            return None

    # ------------------------------------------------------------------ pattern
    def _classify_pattern(
        self,
        event: dict[str, Any],
        df: pd.DataFrame,
        idx: int,
        affected_sensor: Optional[str],
        observed_value: Optional[float],
        baseline: dict[str, Any],
        feature_columns: list[str],
        feature_values: dict[str, Any],
        sibling_events: list[dict[str, Any]],
    ) -> AnomalyExplanation:
        score = self._coerce(event.get("anomaly_score"))
        threshold = self._coerce(event.get("threshold"))
        severity = str(event.get("severity") or "WARNING")
        category = str(event.get("category") or "WARNING")

        median = baseline.get("median")
        std = baseline.get("std") or 0.0
        vmin = baseline.get("min")
        vmax = baseline.get("max")
        prev = baseline.get("prev")
        nxt = baseline.get("next")
        typical_step = baseline.get("typical_step") or 0.0
        pre_slope = baseline.get("pre_slope") or 0.0
        n_baseline = baseline.get("n_baseline") or 0

        direction: Optional[str] = None
        if observed_value is not None and median is not None:
            direction = "high" if observed_value > median else "low"

        # --- sensor malfunction / stuck ---------------------------------
        is_fault = bool(event.get("is_sensor_fault"))
        if is_fault or "SENSOR FAULT" in str(category).upper():
            return AnomalyExplanation(
                pattern="Possible sensor malfunction (stuck / constant / missing reading)",
                pattern_confidence=0.85,
                direction=direction,
            )

        cur = observed_value
        is_spike = False
        is_drop = False
        if median is not None and std > 0 and cur is not None:
            if cur > vmax + self.spike_multiplier * std:
                is_spike = True
            elif cur < vmin - self.drop_multiplier * std:
                is_drop = True

        # --- sudden spike / drop ----------------------------------------
        step = abs(cur - prev) if (cur is not None and prev is not None) else None
        unusual_rate = (
            step is not None and typical_step > 0 and
            step > self.rate_multiplier * typical_step
        )

        # Sustained abnormal: anomaly row plus neighbours outside normal band.
        sustained = False
        if median is not None and std > 0 and cur is not None and n_baseline >= 4:
            lo = median - self.spike_multiplier * std
            hi = median + self.spike_multiplier * std
            outside = cur < lo or cur > hi
            neighbour_outside = 0
            for off in (-1, 1):
                j = idx + off
                if 0 <= j < len(df) and affected_sensor and affected_sensor in df.columns:
                    v = self._coerce(df[affected_sensor].iloc[j])
                    if v is not None and (v < lo or v > hi):
                        neighbour_outside += 1
            if outside and neighbour_outside >= 1:
                sustained = True

        # Gradual drift: consistent pre-anomaly slope carrying value outside band.
        drift = False
        if median is not None and std > 0 and cur is not None and pre_slope is not None:
            band_half = self.spike_multiplier * std
            if abs(pre_slope) * max(1, self.baseline_window) > band_half:
                drift = True

        # Inconsistent with correlated sensors.
        correlated_deviating = baseline.get("correlated_deviating") or []
        correlated_normal = baseline.get("correlated_normal") or []
        inconsistent = (
            cur is not None and median is not None and std > 0 and
            abs(cur - median) > self.spike_multiplier * std and
            len(correlated_normal) > 0 and len(correlated_deviating) == 0
        )

        # --- choose primary pattern -------------------------------------
        if sustained:
            pattern = "Sustained abnormal value"
            confidence = 0.82
        elif is_spike:
            pattern = "Sudden spike"
            confidence = 0.85
        elif is_drop:
            pattern = "Sudden drop"
            confidence = 0.85
        elif unusual_rate:
            pattern = "Unusual rate of change (rapid change)"
            confidence = 0.78
        elif drift:
            pattern = "Gradual drift"
            confidence = 0.75
        elif inconsistent:
            pattern = "Inconsistent with correlated sensors"
            confidence = 0.72
        elif baseline.get("std") and n_baseline >= 4:
            pattern = "Unexpected fluctuation"
            confidence = 0.65
        else:
            pattern = "Anomalous reading"
            confidence = 0.55

        return AnomalyExplanation(
            pattern=pattern,
            pattern_confidence=confidence,
            direction=direction,
        )

    # ------------------------------------------------------------------ narrative sections
    def _write_observed(
        self,
        event: dict[str, Any],
        affected_sensor: Optional[str],
        observed_value: Optional[float],
        baseline: dict[str, Any],
        pattern: AnomalyExplanation,
    ) -> str:
        ts = event.get("timestamp", "unknown time")
        sensor_txt = affected_sensor or "the affected variable"
        val_txt = (
            f"{observed_value:.4g}"
            if observed_value is not None else "not recorded"
        )
        score = self._coerce(event.get("anomaly_score"))
        score_txt = f" (anomaly score {score:.3f})" if score is not None else ""
        med = baseline.get("median")
        med_txt = f"{med:.4g}" if med is not None else "no baseline available"

        return (
            f"At {ts}, {sensor_txt} read {val_txt}{score_txt}. "
            f"The recent normal level for this sensor is approximately {med_txt}."
        )

    def _write_abnormal(
        self,
        event: dict[str, Any],
        affected_sensor: Optional[str],
        observed_value: Optional[float],
        baseline: dict[str, Any],
        pattern: AnomalyExplanation,
    ) -> str:
        sensor_txt = affected_sensor or "the affected variable"
        cur = observed_value
        med = baseline.get("median")
        std = baseline.get("std") or 0.0
        vmin = baseline.get("min")
        vmax = baseline.get("max")

        parts: list[str] = []
        if pattern.pattern.startswith("Possible sensor malfunction"):
            parts.append(
                f"{sensor_txt} shows signs of a sensor fault: the reading is "
                "persistently constant, stuck, or missing over consecutive samples, "
                "which is inconsistent with normal dynamic behaviour."
            )
        elif pattern.pattern == "Sudden spike":
            parts.append(
                f"{sensor_txt} spiked suddenly to {cur if cur is not None else 'an extreme'} "
                f"well above its recent normal range (approx. {vmin} to {vmax})."
            )
        elif pattern.pattern == "Sudden drop":
            parts.append(
                f"{sensor_txt} dropped suddenly to {cur if cur is not None else 'an extreme'} "
                f"well below its recent normal range (approx. {vmin} to {vmax})."
            )
        elif pattern.pattern == "Sustained abnormal value":
            parts.append(
                f"{sensor_txt} remained at an abnormal level ({cur if cur is not None else 'n/a'}) "
                "across consecutive samples, rather than returning to normal."
            )
        elif pattern.pattern == "Gradual drift":
            parts.append(
                f"{sensor_txt} has been drifting away from its normal level over "
                "several consecutive samples until it crossed the abnormal band."
            )
        elif pattern.pattern == "Unusual rate of change (rapid change)":
            parts.append(
                f"{sensor_txt} changed by an unusually large amount between consecutive "
                "samples compared with its typical step size."
            )
        elif pattern.pattern == "Inconsistent with correlated sensors":
            parts.append(
                f"{sensor_txt} deviates strongly from its normal level while closely "
                "correlated sensors remain within their normal ranges."
            )
        elif pattern.pattern == "Unexpected fluctuation":
            parts.append(
                f"{sensor_txt} fluctuated unexpectedly relative to its recent behaviour."
            )
        else:
            parts.append(
                f"{sensor_txt} registered a reading ({cur if cur is not None else 'n/a'}) "
                "that the detection model flagged as abnormal."
            )

        if med is not None and std > 0 and cur is not None:
            ratio = abs(cur - med) / std
            parts.append(
                f"This is approximately {ratio:.1f} local standard deviations from "
                f"the recent median ({med:.4g})."
            )
        sev = event.get("severity", "WARNING")
        parts.append(f"Severity assigned by the detector: {sev}.")
        return " ".join(parts)

    def _write_difference(
        self,
        event: dict[str, Any],
        affected_sensor: Optional[str],
        observed_value: Optional[float],
        baseline: dict[str, Any],
        pattern: AnomalyExplanation,
    ) -> str:
        sensor_txt = affected_sensor or "the affected variable"
        cur = observed_value
        prev = baseline.get("prev")
        nxt = baseline.get("next")
        med = baseline.get("median")
        typical_step = baseline.get("typical_step")
        pre_slope = baseline.get("pre_slope")
        parts: list[str] = []

        if pattern.pattern.startswith("Possible sensor malfunction"):
            parts.append(
                "Unlike normal operation where this sensor varies over time, the "
                "reading stays effectively unchanged across consecutive samples."
            )
        elif pattern.pattern == "Sudden spike":
            parts.append(
                f"Immediately before the anomaly, {sensor_txt} was around "
                f"{prev if prev is not None else 'a normal level'} and then jumped to "
                f"{cur if cur is not None else 'an extreme value'} — a sharp departure "
                "from the preceding behaviour."
            )
        elif pattern.pattern == "Sudden drop":
            parts.append(
                f"Immediately before the anomaly, {sensor_txt} was around "
                f"{prev if prev is not None else 'a normal level'} and then fell to "
                f"{cur if cur is not None else 'an extreme value'} — a sharp departure "
                "from the preceding behaviour."
            )
        elif pattern.pattern == "Sustained abnormal value":
            parts.append(
                f"The abnormal value persisted across consecutive samples (next sample "
                f"around {nxt if nxt is not None else 'n/a'}), indicating this is not "
                "a momentary glitch."
            )
        elif pattern.pattern == "Gradual drift":
            parts.append(
                f"The sensor showed a pre-anomaly trend (slope approx. {pre_slope:.4g} "
                f"per sample) carrying it steadily outside the normal band."
            )
        elif pattern.pattern == "Unusual rate of change (rapid change)":
            parts.append(
                f"The step from the previous sample ({prev if prev is not None else 'n/a'} "
                f"to {cur if cur is not None else 'n/a'}) is far larger than the typical "
                f"step size ({typical_step if typical_step else 'n/a'})."
            )
        elif pattern.pattern == "Inconsistent with correlated sensors":
            parts.append(
                "Related sensors that normally move together stayed within their normal "
                "bands at the same timestamp, pointing to a sensor-specific rather than "
                "plant-wide event."
            )
        else:
            parts.append(
                "The reading sits outside the envelope formed by the surrounding "
                f"samples (recent min/max approx. "
                f"{baseline.get('min')} / {baseline.get('max')})."
            )
        return " ".join(parts)

    def _write_statistical_evidence(
        self,
        event: dict[str, Any],
        affected_sensor: Optional[str],
        observed_value: Optional[float],
        baseline: dict[str, Any],
        pattern: AnomalyExplanation,
    ) -> str:
        med = baseline.get("median")
        std = baseline.get("std") or 0.0
        n = baseline.get("n_baseline") or 0
        vmin = baseline.get("min")
        vmax = baseline.get("max")
        cur = observed_value
        score = self._coerce(event.get("anomaly_score"))
        threshold = self._coerce(event.get("threshold"))

        parts: list[str] = []
        if pattern.pattern.startswith("Possible sensor malfunction"):
            parts.append(
                "Evidence: rolling standard deviation over consecutive samples is near "
                "zero and/or missing-value ratio is high for this sensor."
            )
        elif med is not None and std > 0 and cur is not None and n >= 3:
            dev = abs(cur - med) / std
            parts.append(
                f"Evidence: current value {cur:.4g} vs recent median {med:.4g} "
                f"(sample std {std:.4g}) — a deviation of {dev:.1f} local standard "
                f"deviations over {n} surrounding samples. Recent range approx. "
                f"{vmin:.4g} to {vmax:.4g}."
            )
        else:
            parts.append(
                "Evidence: the detection model flagged this point as anomalous; "
                "insufficient surrounding samples to compute a robust local baseline."
            )
        if score is not None and threshold is not None and threshold > 0:
            parts.append(
                f"Model score {score:.3f} against threshold {threshold:.3f}."
            )
        return " ".join(parts)

    def _write_possible_reasons(
        self,
        event: dict[str, Any],
        affected_sensor: Optional[str],
        observed_value: Optional[float],
        baseline: dict[str, Any],
        pattern: AnomalyExplanation,
        feature_columns: list[str],
    ) -> str:
        sensor_txt = affected_sensor or "the affected variable"
        cur = observed_value
        med = baseline.get("median")
        std = baseline.get("std") or 0.0
        parts: list[str] = []

        if pattern.pattern.startswith("Possible sensor malfunction"):
            parts.append(
                f"Likely explanation: {sensor_txt} may be malfunctioning — e.g. a "
                "stuck sensor, signal conditioning fault, or communication dropout. "
                "This is suggested by the constant/persistent reading, not proven."
            )
            parts.append(
                "Possible contributing factors: wiring/signal integrity issue, "
                "sensor calibration drift, or a faulty transmitter."
            )
        elif pattern.pattern == "Sudden spike":
            parts.append(
                f"Likely explanation: a sudden process disturbance pushed "
                f"{sensor_txt} above its normal range (current {cur}, typical "
                f"median {med}). This may reflect an abnormal pressure/flow/temperature "
                "buildup or a control action."
            )
            parts.append(
                "Possible contributing factors: valve or actuator movement, "
                "control setpoint change, feed disturbance, or electrical noise."
            )
        elif pattern.pattern == "Sudden drop":
            parts.append(
                f"Likely explanation: {sensor_txt} fell suddenly below its normal "
                f"range (current {cur}, typical median {med}), possibly due to a loss "
                "of flow, pressure release, or isolation of the measured point."
            )
            parts.append(
                "Possible contributing factors: valve closure, pump trip, sensor "
                "fouling, or signal loss."
            )
        elif pattern.pattern == "Sustained abnormal value":
            parts.append(
                f"Likely explanation: the process settled at an abnormal operating "
                f"point for {sensor_txt}; the value did not self-recover."
            )
            parts.append(
                "Possible contributing factors: control loop not maintaining setpoint, "
                "changed operating conditions, or equipment degradation."
            )
        elif pattern.pattern == "Gradual drift":
            parts.append(
                f"Likely explanation: {sensor_txt} drifted gradually out of its normal "
                "band, suggesting slow degradation or a slowly changing process condition."
            )
            parts.append(
                "Possible contributing factors: sensor calibration drift, fouling, "
                "wear, or ambient condition change."
            )
        elif pattern.pattern == "Unusual rate of change (rapid change)":
            parts.append(
                f"Likely explanation: {sensor_txt} changed faster than its typical "
                "rate of change, indicating a sharp, transient disturbance."
            )
            parts.append(
                "Possible contributing factors: sudden valve actuation, trip, or "
                "electrical interference."
            )
        elif pattern.pattern == "Inconsistent with correlated sensors":
            parts.append(
                f"Likely explanation: {sensor_txt} deviates while related sensors do "
                "not, which points toward a sensor- or signal-specific issue rather "
                "than a plant-wide condition change."
            )
            parts.append(
                "Possible contributing factors: sensor fault, wiring issue, or "
                "localized measurement error."
            )
        else:
            parts.append(
                "Likely explanation: the detector flagged an unusual reading, but the "
                "available data does not isolate a single cause."
            )
            parts.append(
                "Possible contributing factors: a genuine process disturbance, "
                "sensor noise, or a transient operating condition."
            )
        parts.append(
            "Note: these are possible explanations drawn from the data pattern. "
            "They do not confirm a specific component failure without further evidence."
        )
        return " ".join(parts)

    def _investigate_sensors(
        self,
        affected_sensor: Optional[str],
        pattern: AnomalyExplanation,
        feature_columns: list[str],
        feature_values: dict[str, Any],
    ) -> list[str]:
        sensors: list[str] = []
        if affected_sensor:
            sensors.append(affected_sensor)
        correlated = {
            "Inconsistent with correlated sensors": [],
        }
        if pattern.pattern == "Inconsistent with correlated sensors":
            # Recommend investigating other correlated sensors that stayed normal.
            for col in feature_columns:
                if col != affected_sensor and col not in sensors:
                    sensors.append(col)
        elif pattern.pattern in ("Sudden spike", "Sudden drop", "Sustained abnormal value"):
            # Add other likely-related process variables if present.
            for col in feature_columns:
                if col != affected_sensor and len(sensors) < 4:
                    sensors.append(col)
        return list(dict.fromkeys(sensors))

    def _write_additional_evidence(
        self,
        event: dict[str, Any],
        affected_sensor: Optional[str],
        pattern: AnomalyExplanation,
        baseline: dict[str, Any],
    ) -> str:
        parts: list[str] = []
        if pattern.pattern.startswith("Possible sensor malfunction"):
            parts.append(
                "Check the raw sensor signal, transmitter health, and whether the "
                "reading returns when the sensor is re-calibrated or replaced."
            )
        elif pattern.pattern == "Sudden spike":
            parts.append(
                "Review valve positions, pump status, and setpoint changes at the "
                "same timestamp; compare pressure, temperature, and flow trends."
            )
        elif pattern.pattern == "Sudden drop":
            parts.append(
                "Confirm isolation valve status, pump/run state, and whether the "
                "sensor was taken offline at the same time."
            )
        elif pattern.pattern == "Sustained abnormal value":
            parts.append(
                "Confirm whether the abnormal value persists over a longer window and "
                "whether related process variables shifted to a new operating point."
            )
        elif pattern.pattern == "Gradual drift":
            parts.append(
                "Compare against recent calibration records and trend the sensor over "
                "days to confirm drift direction and rate."
            )
        elif pattern.pattern == "Unusual rate of change (rapid change)":
            parts.append(
                "Examine the high-resolution signal around the timestamp to confirm "
                "the step is real and not a quantization/communication artifact."
            )
        elif pattern.pattern == "Inconsistent with correlated sensors":
            parts.append(
                "Check the correlated sensors' health and verify the affected sensor's "
                "wiring and signal conditioning."
            )
        else:
            parts.append(
                "Correlate the event with operator logs and maintenance records for "
                "the same period."
            )
        return " ".join(parts)

    def _recommendations(
        self,
        event: dict[str, Any],
        affected_sensor: Optional[str],
        pattern: AnomalyExplanation,
        baseline: dict[str, Any],
    ) -> list[str]:
        sev = str(event.get("severity", "WARNING")).lower()
        sensor_txt = affected_sensor or "the affected sensor"
        recs: list[str] = []
        recs.append(f"Inspect {sensor_txt} and its transmitter/signal wiring.")
        recs.append("Compare the affected sensor reading with related sensors at the same timestamp.")

        if pattern.pattern.startswith("Possible sensor malfunction"):
            recs += [
                "Verify calibration and signal integrity of the affected sensor.",
                "If the abnormal pattern persists, inspect/replace the sensor or transmitter.",
            ]
        elif pattern.pattern in ("Sudden spike", "Sudden drop"):
            recs += [
                "Check recent operating conditions and setpoint changes.",
                "Inspect relevant equipment (valves, pumps, heaters) if the abnormal pattern persists.",
            ]
        elif pattern.pattern == "Sustained abnormal value":
            recs += [
                "Confirm whether the value remains abnormal over a longer window.",
                "Inspect relevant equipment if the abnormal pattern persists.",
            ]
        elif pattern.pattern == "Gradual drift":
            recs += [
                "Verify calibration against a reference instrument.",
                "Schedule sensor inspection or replacement at the next maintenance window.",
            ]
        elif pattern.pattern == "Unusual rate of change (rapid change)":
            recs += [
                "Confirm the step is a real process change and not a signal artifact.",
                "Continue monitoring if isolated and low severity.",
            ]
        elif pattern.pattern == "Inconsistent with correlated sensors":
            recs += [
                "Verify signal integrity and wiring for the affected sensor.",
                "Check the health of the correlated sensors used as reference.",
            ]
        else:
            recs.append("Continue monitoring if isolated and low severity.")

        if sev == "critical":
            recs.insert(0, "Treat as high priority — raise with the shift engineer immediately.")
        elif sev == "warning":
            recs.insert(0, "Treat as a warning — schedule inspection before the next shift.")

        # Deduplicate while preserving order.
        seen: set[str] = set()
        deduped: list[str] = []
        for r in recs:
            if r not in seen:
                seen.add(r)
                deduped.append(r)
        return deduped

    def _fallback_explanation(self, event: dict[str, Any]) -> AnomalyExplanation:
        ts = event.get("timestamp", "unknown time")
        score = self._coerce(event.get("anomaly_score"))
        return AnomalyExplanation(
            pattern="Anomalous reading",
            pattern_confidence=0.5,
            observed=f"At {ts}, a reading was flagged as anomalous "
                     f"(score {score:.3f}" + (")" if score is not None else ") available."),
            abnormal="The detector marked this point as abnormal, but surrounding "
                     "context could not be retrieved.",
            difference="No surrounding time-series context available for comparison.",
            statistical_evidence="Model score flagged the point; no local baseline computed.",
            possible_reasons=(
                "Likely explanation: a genuine process disturbance or transient. "
                "Possible contributing factors: sensor noise or a short-lived operating "
                "condition. Not confirmed by data."
            ),
            investigate_sensors=[],
            additional_evidence="Correlate with operator logs for the same period.",
            recommendations=[
                "Inspect the affected sensor and compare with related sensors.",
                "Continue monitoring if isolated and low severity.",
            ],
        )


explanation_engine = AnomalyExplanationEngine()
