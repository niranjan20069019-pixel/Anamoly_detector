"""Chart intelligence: dataset-driven visualization recommendation helpers.

Pure, side-effect-free helpers used by the backend visualization service and
the analysis pipeline:

- Sensor summaries with robust (median/MAD) normal-range estimates.
- Scale analysis to detect sensors with incompatible value ranges.
- Primary-sensor ranking that prefers sensors showing strong deviations
  (spikes/drops), so charts surface the most informative signals first.
- Extremes-preserving downsampling of large series to a render budget.
- A deterministic chart-recommendation rule set based on dataset shape,
  ground-truth labels, and available model outputs.

Nothing in this module fabricates anomaly scores; it only shapes data that the
detection pipeline already produced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

# Render budgets (points). Rows sent to the browser stay small enough that a
# chart with tens of sensors remains responsive.
DEFAULT_MAX_POINTS = 1500
DEFAULT_MAX_SCORE_POINTS = 4000

# A sensor whose typical magnitude is this many times larger than another
# sensor's cannot share a Y-axis without hiding the smaller signal.
_MIXED_SCALE_RATIO = 20.0

# Robust z-score above which a sensor row counts as a strong deviation.
_DEVIATION_Z = 6.0

# A sustained level shift (in robust sigmas) between the first and last
# quarter of the series marks an attack-drift sensor even without spikes.
_LEVEL_SHIFT_Z = 2.0


@dataclass
class SensorSummary:
    """Robust per-sensor statistics used for charting and recommendations."""

    name: str
    count: int
    missing: int
    min: float
    max: float
    mean: float
    std: float
    median: float
    mad: float
    # Estimated normal operating band (robust, from the series itself).
    normal_low: float
    normal_high: float
    range: float
    # Relative variability: std / range (0 = flat sensor).
    variability: float
    # Largest robust deviation observed anywhere in the series.
    max_robust_z: float
    # Level shift between the first and last quarter of the series, in robust
    # sigmas — captures attack-driven drift that never produces one spike.
    level_shift_z: float
    # Value range relative to the sensor's typical level.
    rel_range: float
    # Number of rows beyond the deviation threshold.
    extreme_rows: int
    scale_group: int = 0

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "count": self.count,
            "missing": self.missing,
            "min": round(self.min, 6),
            "max": round(self.max, 6),
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "median": round(self.median, 6),
            "mad": round(self.mad, 6),
            "normal_low": round(self.normal_low, 6),
            "normal_high": round(self.normal_high, 6),
            "range": round(self.range, 6),
            "variability": round(self.variability, 6),
            "max_robust_z": round(self.max_robust_z, 4),
            "level_shift_z": round(self.level_shift_z, 4),
            "rel_range": round(self.rel_range, 6),
            "extreme_rows": int(self.extreme_rows),
            "scale_group": int(self.scale_group),
        }


@dataclass
class ChartRecommendation:
    """Recommended visualization for a dataset/run combination."""

    chart_type: str
    reason: str
    reasons: list[str] = field(default_factory=list)
    primary_sensors: list[str] = field(default_factory=list)
    label: str = ""
    available_types: list[dict] = field(default_factory=list)
    label_note: Optional[str] = None
    model_note: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "chart_type": self.chart_type,
            "label": self.label or self.chart_type,
            "reason": self.reason,
            "reasons": self.reasons,
            "primary_sensors": self.primary_sensors,
            "available_types": self.available_types,
            "label_note": self.label_note,
            "model_note": self.model_note,
        }


# Chart-type catalogue shared with the frontend.
CHART_TYPES: dict[str, str] = {
    "sensor_line": "Single-sensor time series with anomaly overlays",
    "ground_truth": "Sensor readings with ground-truth attack markers",
    "normalized": "Normalized multivariate sensor comparison",
    "small_multiples": "Individual charts per sensor (small multiples)",
    "score": "Anomaly score with model threshold",
    "timeline": "Anomaly detection timeline",
    "overview": "Dataset overview (no model executed)",
}


def _robust_stats(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 0.0
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    if mad <= 0:
        mad = float(np.std(finite)) or 1e-9
    return median, mad


def _level_shift_z(finite: np.ndarray, mad: float) -> float:
    """Robust-sigma shift between the first and last quarter of the series."""
    n = finite.size
    if n < 8 or mad <= 0:
        return 0.0
    q = max(1, n // 4)
    head = finite[:q]
    tail = finite[-q:]
    sigma = 1.4826 * mad
    if sigma <= 0:
        return 0.0
    return float(abs(tail.mean() - head.mean()) / sigma)


def summarize_sensors(df: pd.DataFrame, feature_columns: list[str]) -> list[SensorSummary]:
    """Compute robust per-sensor statistics for charting."""
    summaries: list[SensorSummary] = []
    n_rows = len(df)
    for col in feature_columns:
        if col not in df.columns:
            continue
        raw = pd.to_numeric(df[col], errors="coerce")
        values = raw.to_numpy(dtype=np.float64)
        finite = values[np.isfinite(values)]
        count = int(finite.size)
        if count == 0:
            summaries.append(
                SensorSummary(
                    name=col, count=0, missing=int(raw.isna().sum()),
                    min=0.0, max=0.0, mean=0.0, std=0.0, median=0.0, mad=0.0,
                    normal_low=0.0, normal_high=0.0, range=0.0,
                    variability=0.0, max_robust_z=0.0, level_shift_z=0.0,
                    rel_range=0.0, extreme_rows=0,
                )
            )
            continue
        vmin, vmax = float(finite.min()), float(finite.max())
        mean = float(finite.mean())
        std = float(finite.std())
        median, mad = _robust_stats(finite)
        vrange = max(vmax - vmin, 0.0)
        variability = float(std / vrange) if vrange > 0 else 0.0
        z = np.abs(finite - median) / mad if mad > 0 else np.zeros_like(finite)
        summaries.append(
            SensorSummary(
                name=col,
                count=count,
                missing=int(raw.isna().sum()),
                min=vmin,
                max=vmax,
                mean=mean,
                std=std,
                median=median,
                mad=mad,
                # Estimated normal band: median +/- 4 robust sigmas, clipped to
                # observed values so the band never invents unobserved levels.
                normal_low=float(max(vmin, median - 4.0 * 1.4826 * mad)),
                normal_high=float(min(vmax, median + 4.0 * 1.4826 * mad)),
                range=vrange,
                variability=variability,
                max_robust_z=float(z.max()) if z.size else 0.0,
                level_shift_z=_level_shift_z(finite, mad),
                rel_range=float(vrange / max(abs(median), 1e-9)) if abs(median) > 1e-9 else 0.0,
                extreme_rows=int((z > _DEVIATION_Z).sum()),
            )
        )
        del z
    _assign_scale_groups(summaries)
    return summaries


def _assign_scale_groups(summaries: list[SensorSummary]) -> None:
    """Group sensors by order of magnitude of their typical level."""
    if not summaries:
        return
    levels = [
        max(abs(s.median), abs(s.std), abs(s.range)) or 1e-12 for s in summaries
    ]
    log_levels = np.log10(np.clip(np.asarray(levels, dtype=np.float64), 1e-12, None))
    # Round to whole decades; sensors within the same decade share a Y-axis.
    for s, lvl in zip(summaries, log_levels):
        s.scale_group = int(np.floor(lvl))


def detect_scale_mismatch(summaries: list[SensorSummary]) -> dict:
    """Report whether sensors live at incompatible value scales."""
    if not summaries:
        return {"mixed_scales": False, "max_ratio": 1.0, "scale_groups": 1}
    levels = [
        max(abs(s.median), abs(s.std), abs(s.range)) or 1e-12 for s in summaries
    ]
    lo, hi = min(levels), max(levels)
    ratio = float(hi / lo) if lo > 0 else float("inf")
    groups = sorted({s.scale_group for s in summaries})
    return {
        "mixed_scales": bool(ratio >= _MIXED_SCALE_RATIO),
        "max_ratio": ratio if np.isfinite(ratio) else 1e12,
        "scale_groups": len(groups),
    }


def select_primary_sensors(summaries: list[SensorSummary], max_sensors: int = 3) -> list[str]:
    """Pick the most informative sensors to chart first.

    Ranking prefers sensors with the largest observed robust deviation
    (spikes), then the largest sustained level shift (attack drift), then
    relative variability — so drifting sensors like a pressure transmitter
    that never spikes are still surfaced, and flat sensors never win.
    """
    if not summaries:
        return []
    usable = [s for s in summaries if s.count > 0]
    ranked = sorted(
        usable,
        key=lambda s: (s.level_shift_z, s.max_robust_z, s.variability),
        reverse=True,
    )
    return [s.name for s in ranked[:max(1, max_sensors)]]


def anomalous_sensors(
    summaries: list[SensorSummary],
    min_z: float = 5.0,
    min_shift: float = _LEVEL_SHIFT_Z,
) -> list[str]:
    """Sensors showing a strong deviation or a sustained level shift."""
    return [
        s.name for s in summaries
        if s.max_robust_z >= min_z or s.level_shift_z >= min_shift
    ]


def downsample_indices(n_rows: int, target: int, preserve: Optional[set[int]] = None) -> list[int]:
    """Return row indices to render, preserving extremes and forced rows.

    Even bucket boundaries keep the overall shape; forced indices (flagged
    anomalies, ground-truth attack rows, and per-sensor extreme rows supplied
    by the caller) guarantee spikes and abnormal events survive downsampling.
    """
    if n_rows <= 0:
        return []
    target = max(1, min(target, n_rows))
    preserve = {i for i in (preserve or set()) if 0 <= i < n_rows}

    if target >= n_rows and not preserve:
        return list(range(n_rows))

    if target >= n_rows:
        return sorted(set(range(n_rows)) | preserve)

    # Evenly spaced boundaries across the full series, always bounded by the
    # first and last rows; forced rows are unioned in afterwards.
    grid = np.linspace(0.0, n_rows - 1, num=target)
    indices = {int(round(g)) for g in grid}
    indices.add(n_rows - 1)
    indices |= preserve
    return sorted(indices)


def build_series_rows(
    df: pd.DataFrame,
    feature_columns: list[str],
    timestamp_column: Optional[str],
    indices: list[int],
    label_column: Optional[str] = None,
) -> list[dict]:
    """Materialize JSON-safe chart rows for the given row indices."""
    rows: list[dict] = []
    ts_available = timestamp_column is not None and timestamp_column in df.columns
    sensor_sets = {c: df[c] for c in feature_columns if c in df.columns}
    label_series = df[label_column] if label_column and label_column in df.columns else None
    for i in indices:
        row: dict = {"row_index": int(i)}
        if ts_available:
            row["timestamp"] = str(df[timestamp_column].iloc[i])
        for col, series in sensor_sets.items():
            val = series.iloc[i]
            row[col] = None if pd.isna(val) else round(float(val), 6)
        if label_series is not None:
            lv = label_series.iloc[i]
            row["__label"] = None if pd.isna(lv) else int(lv)
        rows.append(row)
    return rows


def extreme_row_indices(summaries: list[SensorSummary], df: pd.DataFrame, max_per_sensor: int = 3) -> set[int]:
    """Row indices of the strongest deviations per sensor (spike preservation)."""
    keep: set[int] = set()
    for s in summaries:
        if s.name not in df.columns or s.max_robust_z <= 0:
            continue
        raw = pd.to_numeric(df[s.name], errors="coerce").to_numpy(dtype=np.float64)
        if raw.size == 0:
            continue
        finite = raw[np.isfinite(raw)]
        median, mad = _robust_stats(finite)
        if mad <= 0:
            continue
        z = np.abs(raw - median) / mad
        order = np.argsort(np.nan_to_num(z, nan=-1.0))[::-1][:max_per_sensor]
        for idx in order:
            if 0 <= idx < raw.size and np.isfinite(z[idx]) and z[idx] >= _DEVIATION_Z:
                keep.add(int(idx))
        # Always keep each sensor's envelope (global min/max rows) so the
        # chart never loses the true extremes during downsampling.
        if np.isfinite(raw).any():
            keep.add(int(np.nanargmax(np.where(np.isfinite(raw), raw, -np.inf))))
            keep.add(int(np.nanargmin(np.where(np.isfinite(raw), raw, np.inf))))
    return keep


def build_score_series(
    timestamps: list,
    scores: list,
    flags: list,
    row_offset: int = 0,
    target: int = DEFAULT_MAX_SCORE_POINTS,
) -> list[dict]:
    """Persistable score series preserving every flagged row."""
    n = len(scores)
    if n == 0:
        return []
    flagged = {i for i, f in enumerate(flags[:n]) if f}
    indices = downsample_indices(n, target, preserve=flagged)
    rows: list[dict] = []
    for i in indices:
        ts = timestamps[i] if i < len(timestamps) else None
        rows.append(
            {
                "row_index": int(i + max(0, row_offset)),
                "timestamp": str(ts) if ts is not None else None,
                "score": round(float(scores[i]), 6),
                "flag": bool(flags[i]) if i < len(flags) else False,
            }
        )
    return rows


def recommend_chart(
    n_sensors: int,
    n_rows: int,
    has_timestamp: bool,
    mixed_scales: bool,
    label_present: bool,
    attack_count: int,
    has_run: bool,
    has_scores: bool,
    primary_sensors: Optional[list[str]] = None,
    has_sensor_faults: bool = False,
) -> ChartRecommendation:
    """Deterministic best-chart selection for the current data and run state.

    Priority (highest first):
    1. Model predictions available -> sensor readings with detected-anomaly
       overlays; the score graph and the detection timeline are surfaced as
       immediately available alternates.
    2. Ground-truth labels with attack rows -> readings with ground-truth
       markers (never confused with model predictions).
    3. Mixed sensor scales -> per-sensor charts / normalized comparison.
    4. Univariate dataset -> single-sensor line chart.
    5. Otherwise -> dataset overview with an explicit "no model executed" note.
    """
    primary = list(primary_sensors or [])
    reasons: list[str] = []

    def _available(type_key: str, why: str) -> dict:
        return {"type": type_key, "label": CHART_TYPES.get(type_key, type_key), "reason": why}

    available: list[dict] = []
    label_note = None
    model_note = None

    # Always-available views.
    available.append(_available("overview", "Dataset trend and statistics before any model run."))
    if n_sensors > 1:
        available.append(
            _available(
                "small_multiples" if mixed_scales else "normalized",
                "Individual sensor charts keep unlike value ranges readable.",
            )
        )
        if mixed_scales:
            available.append(
                _available("normalized", "Compare sensor shapes on one normalized axis; tooltips keep raw values.")
            )

    if label_present:
        if attack_count and attack_count > 0:
            available.append(
                _available("ground_truth", "Ground-truth attack labels can be overlaid as separate markers.")
            )
        else:
            label_note = (
                "Ground-truth label column exists but contains no attack rows. "
                "This does not mean the dataset is anomaly-free: unsupervised models may still "
                "detect unusual behaviour."
            )

    if has_run:
        available.append(
            _available("sensor_line", "Sensor readings with model-detected anomaly overlays.")
        )
        if has_scores:
            available.append(_available("score", "Model anomaly scores over time with the decision threshold."))
        available.append(_available("timeline", "Normal / warning / critical / sensor-fault periods over time."))
        model_note = (
            "Model predictions and anomaly scores are separated from ground-truth labels; "
            "overlays are only shown for the selected run."
        )
    else:
        model_note = (
            "Model-based anomaly detection has not been executed for this dataset "
            "yet, so no detection overlays or anomaly scores are shown."
        )

    chart_type = "overview"
    reason = ""

    if has_run:
        chart_type = "sensor_line"
        reasons.append("A completed model run exists, so sensor readings with detected-anomaly overlays explain the detection best.")
        if has_scores:
            reasons.append("Anomaly scores and the model threshold are available; open the anomaly-score view for the model's decision perspective.")
        if has_sensor_faults:
            reasons.append("Sensor-fault candidates were flagged by the assessment engine and appear in purple on the timeline.")
        reason = reasons[0]
    elif label_present and attack_count and attack_count > 0:
        chart_type = "ground_truth"
        reasons.append(
            f"Ground-truth labels contain {attack_count} attack rows, so readings with ground-truth markers show what really happened."
        )
        reasons.append("Run a detection model to overlay predicted anomalies next to these labels.")
        reason = reasons[0]
    elif mixed_scales and n_sensors > 1:
        chart_type = "small_multiples" if n_sensors > 6 else "normalized"
        reasons.append(
            f"{n_sensors} sensors span incompatible value ranges, so a shared Y-axis would hide smaller signals."
        )
        reason = reasons[0]
    elif n_sensors == 1:
        chart_type = "sensor_line"
        reasons.append("The dataset is univariate: a single-sensor time-series line chart is the clearest view.")
        reason = reasons[0]
    elif n_sensors > 1:
        chart_type = "normalized"
        reasons.append(f"{n_sensors} sensors share comparable scales; a normalized comparison keeps their shapes comparable.")
        reason = reasons[0]

    if not has_timestamp:
        reasons.append("No timestamp column was detected, so record index is used on the X-axis.")

    return ChartRecommendation(
        chart_type=chart_type,
        label=CHART_TYPES.get(chart_type, chart_type),
        reason=reason,
        reasons=reasons,
        primary_sensors=primary,
        available_types=available,
        label_note=label_note,
        model_note=model_note,
    )
