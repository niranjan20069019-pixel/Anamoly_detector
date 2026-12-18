"""Intelligent Auto Model Selector.

Uses dataset characteristics from DatasetProfile to recommend the most
appropriate anomaly detection model.  Implements a scoring engine that
evaluates every eligible model against compatibility criteria.

Design rules:
- Never train deep learning models when a fast statistical model is sufficient.
- Never claim accuracy predictions without ground-truth labels.
- Scores are compatibility estimates, not accuracy estimates.
- Always return a fallback model so the pipeline never stalls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ml.src.dataset_profiler import DatasetProfile


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------


@dataclass
class ModelScore:
    """Compatibility score for one model."""

    model: str
    score: float            # 0–100, higher = better fit
    reasons: list[str] = field(default_factory=list)
    disqualifiers: list[str] = field(default_factory=list)
    compatible: bool = True


@dataclass
class ModelSelectionResult:
    """Full output of the intelligent model selection engine."""

    primary_model: str
    secondary_model: Optional[str]
    selection_reason: str
    compatibility_score: float          # 0–100 for primary model
    estimated_cost: str                 # low | medium | high
    all_scores: list[ModelScore] = field(default_factory=list)
    alternative_models: list[str] = field(default_factory=list)
    dataset_summary: dict = field(default_factory=dict)
    ensemble_recommended: bool = False


# ---------------------------------------------------------------------------
# Individual model scoring rules
# ---------------------------------------------------------------------------

# Maps model name → (base_score, list of conditions)
# Conditions are lambda(profile) → (delta_score, reason_str)

def _score_robust_zscore(profile: DatasetProfile) -> ModelScore:
    score = 50.0
    reasons = []
    disqs = []

    if profile.is_univariate:
        score += 20
        reasons.append("Best suited for univariate data")
    elif profile.n_numeric_features <= 3:
        score += 10
        reasons.append("Works well with few features")
    else:
        score -= 10

    if profile.has_extreme_outliers:
        score += 15
        reasons.append("MAD-based threshold handles extreme outliers well")

    if profile.n_rows < 1000:
        score += 10
        reasons.append("Low computational cost for small datasets")

    if profile.missing_value_pct > 20:
        score -= 10
        disqs.append("High missing-value rate may affect median/MAD estimates")

    if profile.n_numeric_features > 15:
        score -= 15
        disqs.append("Modified z-score is less powerful on high-dimensional data")

    score = max(0.0, min(100.0, score))
    return ModelScore(
        model="robust_zscore",
        score=score,
        reasons=reasons,
        disqualifiers=disqs,
        compatible=len(disqs) == 0 or score > 20,
    )


def _score_isolation_forest(profile: DatasetProfile) -> ModelScore:
    score = 55.0
    reasons = []
    disqs = []

    if not profile.is_univariate:
        score += 15
        reasons.append("Handles multivariate numerical data effectively")

    if 500 <= profile.n_rows <= 200_000:
        score += 10
        reasons.append("Dataset size is optimal for Isolation Forest")

    if profile.n_numeric_features >= 3:
        score += 5
        reasons.append("Benefits from multiple numerical features")

    if profile.has_extreme_outliers:
        score += 10
        reasons.append("Isolation is effective when anomalies are truly extreme")

    if profile.missing_value_pct > 30:
        score -= 15
        disqs.append("Isolation Forest requires complete feature vectors")

    # Very small datasets are not ideal
    if profile.n_rows < 100:
        score -= 20
        disqs.append("Insufficient data for reliable tree construction")

    # Temporal patterns: IF ignores time ordering
    if profile.autocorrelation_strength > 0.7:
        score -= 10
        disqs.append("Strong temporal autocorrelation; sequential models may fit better")

    score = max(0.0, min(100.0, score))
    return ModelScore(
        model="isolation_forest",
        score=score,
        reasons=reasons,
        disqualifiers=disqs,
        compatible=profile.n_rows >= 50,
    )


def _score_lstm_autoencoder(profile: DatasetProfile) -> ModelScore:
    score = 40.0
    reasons = []
    disqs = []

    # Needs enough rows to form windows and train
    min_rows = 200
    if profile.n_rows < min_rows:
        score -= 30
        disqs.append(f"Too few rows (need >= {min_rows}) for LSTM window training")

    if profile.has_timestamp and not profile.sampling_irregular:
        score += 15
        reasons.append("Regular timestamps enable effective sequential modelling")

    if profile.autocorrelation_strength > 0.4:
        score += 15
        reasons.append("Strong temporal autocorrelation; LSTM captures it well")

    if profile.has_seasonality:
        score += 10
        reasons.append("Seasonality detected; LSTM reconstruction learns it")

    if profile.has_trend:
        score += 5
        reasons.append("Trend is learnable by LSTM reconstruction")

    if profile.estimated_cost == "high":
        score -= 10
        disqs.append("High computational cost for training on large datasets")

    if profile.n_numeric_features < 2:
        score -= 5

    if profile.missing_value_pct > 25:
        score -= 10
        disqs.append("High missing rate may hurt LSTM window quality")

    score = max(0.0, min(100.0, score))
    compatible = profile.n_rows >= min_rows
    return ModelScore(
        model="lstm_autoencoder",
        score=score,
        reasons=reasons,
        disqualifiers=disqs,
        compatible=compatible,
    )


def _score_usad(profile: DatasetProfile) -> ModelScore:
    score = 40.0
    reasons = []
    disqs = []

    min_rows = 300
    if profile.n_rows < min_rows:
        score -= 30
        disqs.append(f"Too few rows (need >= {min_rows}) for USAD window training")

    if not profile.is_univariate and profile.n_numeric_features >= 3:
        score += 20
        reasons.append("Adversarial dual-decoder well-suited for multivariate patterns")

    if profile.autocorrelation_strength > 0.5:
        score += 10
        reasons.append("Strong sequential dependence benefits USAD encoder")

    if profile.has_seasonality:
        score += 10
        reasons.append("USAD captures complex temporal dependencies including seasonality")

    if profile.estimated_cost == "high":
        score -= 15
        disqs.append("USAD adversarial training is computationally expensive")

    if profile.missing_value_pct > 25:
        score -= 10

    if profile.n_numeric_features == 1:
        score -= 10
        disqs.append("USAD is designed for multivariate data")

    score = max(0.0, min(100.0, score))
    compatible = profile.n_rows >= min_rows and profile.n_numeric_features >= 2
    return ModelScore(
        model="usad",
        score=score,
        reasons=reasons,
        disqualifiers=disqs,
        compatible=compatible,
    )


def _score_tranad(profile: DatasetProfile) -> ModelScore:
    """TranAD: Transformer-based, multi-variate, attention-aware.

    TranAD is not currently in the codebase as a standalone model.
    It maps to the USAD implementation with higher feature requirements.
    Score is computed but it won't be selected unless a TranAD adapter exists.
    """
    score = 35.0
    reasons: list[str] = []
    disqs: list[str] = ["TranAD model is not yet registered — selection is informational only"]

    if profile.n_numeric_features >= 5:
        score += 20
        reasons.append("Multi-variate transformer optimal for >= 5 features")

    if profile.autocorrelation_strength > 0.6:
        score += 15
        reasons.append("Transformer attention captures long-range temporal dependencies")

    if profile.n_rows < 500:
        score -= 20
        disqs.append("TranAD requires substantial training data")

    if profile.estimated_cost == "high":
        score -= 10

    score = max(0.0, min(100.0, score))
    # Mark incompatible — the pipeline falls back when selected
    return ModelScore(
        model="tranad",
        score=score,
        reasons=reasons,
        disqualifiers=disqs,
        compatible=False,  # Not implemented; informational only
    )


def _score_lstm_forecasting(profile: DatasetProfile) -> ModelScore:
    score = 30.0
    reasons = []
    disqs = []

    if profile.has_trend:
        score += 20
        reasons.append("Strong trend detected; forecasting residuals reveal deviations")

    if profile.has_timestamp and not profile.sampling_irregular:
        score += 10
        reasons.append("Regular time axis required for forecasting")

    if profile.n_rows < 200:
        score -= 25
        disqs.append("Insufficient data for LSTM sequence training")

    if profile.autocorrelation_strength > 0.6:
        score += 15
        reasons.append("High autocorrelation makes future values predictable")

    if profile.estimated_cost == "high":
        score -= 10

    if profile.has_extreme_outliers and not profile.has_trend:
        score -= 10
        disqs.append("Forecasting works best when anomalies are residuals, not spikes")

    score = max(0.0, min(100.0, score))
    compatible = profile.n_rows >= 200 and profile.has_timestamp
    return ModelScore(
        model="lstm_forecasting",
        score=score,
        reasons=reasons,
        disqualifiers=disqs,
        compatible=compatible,
    )


# ---------------------------------------------------------------------------
# Main selector
# ---------------------------------------------------------------------------

_SCORERS = [
    _score_robust_zscore,
    _score_isolation_forest,
    _score_lstm_autoencoder,
    _score_usad,
    _score_tranad,
    _score_lstm_forecasting,
]

# Models available in the implemented pipeline
_AVAILABLE_MODELS = {
    "robust_zscore",
    "isolation_forest",
    "lstm_autoencoder",
    "usad",
    "lstm_forecasting",
}


def select_model(profile: DatasetProfile) -> ModelSelectionResult:
    """Select the best anomaly detection model for the given dataset profile.

    Rules:
    1. Score every model.
    2. Filter to compatible, available models.
    3. Pick the highest scorer.
    4. If the top score is close (< 10 pts gap) to the second, consider ensemble.
    5. Always return a fallback if no model qualifies.

    Args:
        profile: DatasetProfile from dataset_profiler.profile_dataset().

    Returns:
        ModelSelectionResult with primary model and alternatives.
    """
    all_scores: list[ModelScore] = []
    for scorer in _SCORERS:
        try:
            ms = scorer(profile)
            all_scores.append(ms)
        except Exception as e:
            # Never crash the pipeline due to a scoring error
            all_scores.append(ModelScore(
                model=getattr(scorer, "__name__", "unknown"),
                score=0.0,
                disqualifiers=[f"Scorer error: {e}"],
                compatible=False,
            ))

    # Filter to available, compatible models
    eligible = [s for s in all_scores if s.compatible and s.model in _AVAILABLE_MODELS]

    # Sort by score descending
    eligible.sort(key=lambda s: s.score, reverse=True)

    # Fallback: always use robust_zscore if nothing qualifies
    if not eligible:
        fallback = next((s for s in all_scores if s.model == "robust_zscore"), None)
        if fallback is None:
            fallback = ModelScore(model="robust_zscore", score=0.0,
                                  reasons=["Fallback: no other models qualified"],
                                  compatible=True)
        eligible = [fallback]

    primary = eligible[0]
    secondary = eligible[1] if len(eligible) > 1 else None

    # Ensemble recommendation: when top two models are close in score and
    # dataset is not too expensive
    ensemble_recommended = (
        len(eligible) >= 2
        and (eligible[0].score - eligible[1].score) < 15
        and profile.estimated_cost != "high"
        and profile.n_rows >= 500
    )

    # Build selection reason
    reason_parts = [f"Selected '{primary.model}' (score {primary.score:.0f}/100)."]
    if primary.reasons:
        reason_parts.append("Reasons: " + "; ".join(primary.reasons[:3]) + ".")
    if primary.disqualifiers:
        reason_parts.append("Caveats: " + "; ".join(primary.disqualifiers[:2]) + ".")

    alternatives = [s.model for s in eligible[1:4]]

    dataset_summary = {
        "n_rows": profile.n_rows,
        "n_features": profile.n_numeric_features,
        "is_univariate": profile.is_univariate,
        "has_timestamp": profile.has_timestamp,
        "sampling_freq_seconds": profile.sampling_freq_seconds,
        "missing_value_pct": round(profile.missing_value_pct, 2),
        "autocorrelation_strength": round(profile.autocorrelation_strength, 3),
        "has_extreme_outliers": profile.has_extreme_outliers,
        "has_trend": profile.has_trend,
        "has_seasonality": profile.has_seasonality,
        "estimated_cost": profile.estimated_cost,
        "large_dataset": profile.large_dataset,
    }

    return ModelSelectionResult(
        primary_model=primary.model,
        secondary_model=secondary.model if secondary else None,
        selection_reason=" ".join(reason_parts),
        compatibility_score=round(primary.score, 1),
        estimated_cost=profile.estimated_cost,
        all_scores=all_scores,
        alternative_models=alternatives,
        dataset_summary=dataset_summary,
        ensemble_recommended=ensemble_recommended,
    )
