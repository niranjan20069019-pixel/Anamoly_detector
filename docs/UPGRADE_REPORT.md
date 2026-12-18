# Upgrade Report — Industrial Time-Series Anomaly Detector (2026-12-18)

All statements below were verified on this machine (Python 3.12.3 venv, 12 CPU
cores, CPU-only torch). Nothing was reset or force-pushed; pre-existing
uncommitted work was preserved and extended in place.

## 1. Repositories cloned and verified (`~/kiro-ml-references`)
Merlion (pre-existing, clean worktree), darts (initial clone failed once,
retry succeeded), Orion, Anomaly-Detection-in-Time-Series-Data, pyod, tsai.
Compatibility facts recorded from each repo's manifests: Merlion is archived and
pins numpy <2 (incompatible with this runtime — reference only); Orion requires
Python <3.12 (reference only); darts needs Python >=3.11 and torch >=2.6 for
torch models. Index with per-repo usage guidance:
`~/kiro-ml-references/REFERENCE_INDEX.md`. None of their dependency sets were
installed into `.venv`.

## 2. Skills
- `~/.kiro/skills/predictive-maintenance`: cloned AWS sample repo, which ships a
  native Kiro-format `SKILL.md` (name matches folder) with `references/` and
  `scripts/`. Base dependencies (numpy/pandas/scikit-learn/scipy/joblib) are
  already satisfied by the project venv; heavy optional extras (AutoGluon,
  SageMaker/Greengrass) intentionally not installed. Kiro recognizes it (listed
  in the skill catalogue as `skill::predictive-maintenance`).
- Project skill `.kiro/skills/industrial-time-series-anomaly-detector/`
  (`SKILL.md` + `references/architecture.md` + `references/workflow.md`) and
  workspace steering `.kiro/steering/anomaly-detector.md` created; Kiro lists
  and activates it (`skill::industrial-time-series-anomaly-detector`).

## 3. Architecture reference and plan
- Single-inspection architecture report: `docs/ARCHITECTURE.md`.
- Persistent checkbox plan with completion tracking: `docs/UPGRADE_PLAN.md`.

## 4. Files modified this session
Backend/services: `backend/app/services/ml_service.py`,
`backend/app/services/analysis_service.py`.
ML engine: `ml/src/data_loader.py`, `ml/src/ensemble.py`,
`ml/src/anomaly_assessment.py`, `ml/src/evaluate.py`,
`ml/src/random_forest_adapter.py`.
Tests/benchmarks/docs (new): `tests/test_data_quality.py`,
`benchmarks/run_benchmarks.py`, `benchmarks/eval_labeled.py`,
`benchmarks/data/` (NAB datasets + labels), `docs/ARCHITECTURE.md`,
`docs/UPGRADE_PLAN.md`, `docs/UPGRADE_REPORT.md`, `.kiro/skills/...`,
`.kiro/steering/anomaly-detector.md`.

## 5. Features implemented / bugs fixed
- Duplicate timestamps no longer reject uploads: resolved keep-last with
  counters (`deduplicated_timestamp_rows`), alongside dropped
  invalid-timestamp rows (`dropped_invalid_timestamp_rows`) and constant-column
  exclusion (`constant_columns`).
- USAD scaler now persisted at training and reused at inference (removed the
  inference-time re-fit that shifted input statistics).
- Ensemble threshold calibration fixed (length-alignment crash previously
  forced the silent 0.5 fallback); threshold is calibrated on the earliest 60%
  reference period at the 95th percentile.
- Ensemble artifact reuse fixed: canonical LSTM scaler copy, USAD `.pth`/`.pt`
  artifact resolution, and stale-artifact retrain fallbacks for LSTM/USAD/IF.
- Training-window cap (4000 evenly spaced windows) for LSTM/USAD training with
  full validation windows retained for threshold calibration.
- Assessment hot loop vectorized (per-sensor median/MAD precomputed once).
- Random Forest: honest unavailability on single-class chronological training
  splits, `predict_proba` shape guard, and score-vector fix (events/scores).
- Anomaly events for row-aligned models now persist dataset timestamps
  (previously wall-clock), and single-model severity uses a score/threshold
  ratio with a top-decile CRITICAL band instead of uniformly WARNING.

## 6. Benchmarks (see `benchmarks/results.json`)
- CSV load/validate: 5k rows ≈ 0.012 s (≈406k rows/s), 50k rows ≈ 0.044 s
  (≈1.14M rows/s); peak tracemalloc 0.68 MB / 6.43 MB.
- Sliding windows: vectorized 0.5 ms (5k) and 1.8 ms (50k) vs naive loop
  2.6/20.3 ms → 4.8–11.6x faster, outputs asserted equal.
- Per-model on 5k rows (fresh training): robust z-score ≈0.005 s; Isolation
  Forest ≈0.17 s; LSTM autoencoder train ≈24.8 s, inference ≈0.29 s;
  USAD train ≈34.5 s, inference ≈0.36 s.
- Ensemble on 5k rows: from a completely empty artifact directory the full
  ensemble (train all four detectors + score) takes ≈58 s; once canonical
  artifacts exist the complete ensemble analysis takes **0.68–0.94 s**
  (≈62–85x), with identical anomaly counts (50/50) and identical calibrated
  thresholds across runs, confirming deterministic artifact reuse.
- Ensemble peak memory ≈9.2 MB (tracemalloc) for 5k rows.

## 7. Labeled evaluation (NAB realKnownCause, `benchmarks/labeled_results.json`)
Univariate series with ground-truth labels; chronological training only;
metrics computed on full-series row alignment. Detection delay was 0 minutes
(immediate) for every detector that fired.

ambient_temperature_system_failure (7k rows, 2 labeled events):
- robust_zscore: precision/recall/F1 = 0 (sustained level shift exceeds MAD
  sensitivity — documented limitation), PR-AUC 0.421.
- isolation_forest: P 0.307 / R 0.760 / F1 0.437, PR-AUC 0.621.
- lstm_autoencoder: F1 0.202, PR-AUC 0.154.
- usad: F1 0.306, PR-AUC 0.308.
- ensemble: P 0.279 / R 0.808 / F1 0.415, PR-AUC 0.463.

cpu_utilization_asg_misconfiguration (9k rows, 1 labeled event):
- robust_zscore: P 0.063 / R 0.776 (many FPs — expected for noisy CPU signal).
- isolation_forest: F1 0.209.
- lstm_autoencoder: P 0.244 / R 0.163 / F1 0.195.
- usad: F1 0.310, PR-AUC 0.339.
- ensemble: P 0.163 / R 0.790 / F1 0.270.

Interpretation (stated as measured, not as universal claims): the ensemble
buys recall on both series at precision cost; auto-selection correctly prefers
Isolation Forest for these multivariate-numeric, weak-seasonality profiles.
Unlabeled uploads never report accuracy — the run records dataset profile,
compatibility-scored selection with reasons, and detection statistics.

## 8. HTTP verification (backend live)
Upload → preview → inspect → auto analysis (selected isolation_forest,
score 95/100, completed in 0.19 s) → anomalies listing → dashboard stats →
anomaly CSV / summary JSON / per-model CSV downloads (HTTP 200). Ensemble run
on a labeled 1.5k-row synthetic set: all four detectors available
(Random Forest correctly unavailable — single-class training split), labeled
precision 0.833 / recall 1.0 / F1 0.909, severity mix CRITICAL 10 /
SENSOR FAULT CANDIDATE 6 / WARNING 2, anomaly timestamps equal dataset
timestamps. Frontend production build (`npm run build`) succeeds.

## 9. Tests
`tests/`: preprocessing, model, integration (upload/invalid/duplicates/labels/
model output contracts/API endpoints/report downloads) plus new
`tests/test_data_quality.py` (duplicate resolution, invalid-timestamp
dropping, constant-column exclusion, USAD scaler round trip, ensemble
threshold calibration and category validity). Final suite: **97 passed**
(1 benign sklearn feature-name warning) in ≈14 s.

## 10. Remaining limitations
- Robust z-score misses slow sustained level shifts on strongly seasonal
  univariate series (shown on NAB ambient temperature); ensemble recall covers
  it at precision cost.
- Deep-model cold training remains minutes-scale on very large CSVs (capped
  at 4k training windows); warm reuse is sub-second.
- Ensemble thresholds calibrate on the earliest 60% reference period and
  assume that period is predominantly normal; labeled calibration or
  point-adjust interval metrics (Merlion/Orion style) are future work.
- Random Forest participates only when the chronological training split
  contains both classes; otherwise it reports unavailable with a reason.
- Detection delay is currently 0-or-None because detectors fire within the
  first scored window of each labeled event on these datasets.

## 11. Run commands
- Start everything: `./start.sh` (backend :8000, frontend :5173).
- Backend only: `PYTHONPATH=$PWD:$PWD/backend .venv/bin/uvicorn
  app.main:create_app --factory --app-dir backend --port 8000`.
- Frontend: `cd frontend && npm run dev` (dev) or `npm run build`.
- Tests: `.venv/bin/python -m pytest tests -q`.
- Benchmarks: `PYTHONPATH=$PWD:$PWD/backend .venv/bin/python
  benchmarks/run_benchmarks.py --rows 5000 50000`.
- Labeled evaluation: `PYTHONPATH=$PWD:$PWD/backend .venv/bin/python
  benchmarks/eval_labeled.py`.

## 12. Intelligent chart visualization engine (this upgrade)

Upgrades the Dataset Chart Explorer from a fixed five-series area chart into a
dataset-aware visualization engine. No existing feature, endpoint, or model
contract was removed; everything below is additive.

### Recommendation engine
- New `ml/src/chart_intelligence.py`: robust per-sensor summaries (median/MAD
  normal band, variability, max robust z, sustained level shift in robust
  sigmas), scale analysis (order-of-magnitude grouping, mixed-scale flag),
  primary-sensor ranking (level shift → spike score → variability, so
  drifting sensors such as P1_B3004 in the boiler attack file rank ahead of
  tiny-noise sensors), extremes-preserving downsampling, score-series
  builder, and a deterministic `recommend_chart` rule set.
- Rule precedence: completed model run → sensor readings with detected-anomaly
  overlays (score graph and timeline surfaced as alternates); ground-truth
  labels with attack rows → readings with ground-truth markers; mixed scales →
  per-sensor charts (many sensors) or normalized comparison (few); univariate
  → single-sensor line chart; otherwise dataset overview with an explicit
  "model not executed" note.
- Ground truth vs predictions are never conflated: ground-truth columns are
  detected even when single-class (all-zero `attack` label now reports
  "no attack rows labelled; unsupervised detections remain meaningful"
  instead of being silently treated as a constant sensor).

### Backend additions
- `GET /api/datasets/{id}/visualization`: sensor stats, scale analysis,
  label info, data-quality notes (invalid/duplicate timestamps, constant
  columns, irregular sampling, missing values), downsampled series rows with
  preserved spike/label/envelope rows, dataset run list, and the recommended
  chart type with reasons.
- `GET /api/analysis/{run_id}/scores`: anomaly events aligned to dataset row
  indices, persisted anomaly score series with the model decision threshold,
  severity counts, sensor-fault rows. Runs without a persisted score series
  report that explicitly instead of inventing scores.
- `GET /api/analysis?dataset_id=`: optional dataset filter for the run list.
- Analysis runs now persist `metrics.score_series` (flag-preserving,
  ≤4 000 points), `row_offset`, `label_column`, and `scored_rows`. Labeled
  evaluation is emitted only when both classes exist (no NaN JSON).

### Frontend (Chart Explorer rewrite)
- Recommendation banner ("Recommended Visualization" with reason, alternates,
  label/model notes), dataset selector, model-run selector, sensor multiselect
  with focus/▲ hints, chart-type selector (sensor+anomalies, ground truth,
  normalized compare, per-sensor charts, anomaly score, detection timeline,
  overview), toggles for anomaly overlay / ground truth / score column /
  normal range, brush zoom with reset, PNG export (SVG stitch), analyzed-data
  CSV export (sensors + label + score/severity), refresh.
- Charts: per-sensor line charts with green normal band, red/orange/purple
  severity-coded anomaly markers, dark-red diamond ground-truth markers and
  tooltips with value, score, threshold and detection status; normalized
  multivariate comparison keeping raw values in tooltips; anomaly-score chart
  with threshold reference line and flagged-point highlighting; timeline with
  normal/warning/critical/sensor-fault lanes.

### Measured overhead (this change)
- `build_score_series` on 200 000 scores: 0.176 s → 4 099 persisted points,
  strictly JSON-serialisable.
- Full visualization payload core (50 000-row upload, 10 sensors):
  0.731 s → 1 524 chart rows, 0.44 MB JSON.
- CSV load/windowing/training paths are untouched; existing benchmark results
  in `benchmarks/results.json` remain the reference for those stages.

### Verification (live backend, real uploads)
- `02_boiler_pressure_attack.csv` (100 rows, 16 sensors, all-zero `attack`
  label): mixed scales detected (max ratio ≈318, 4 scale groups), primary
  sensors `P1_B4002, P1_B3004, P1_FCV03D`, drifted sensors
  `P1_B3004, P1_B4002` flagged, recommendation = per-sensor charts with the
  all-zero-label note; robust-z-score run completed with 0 anomalies and its
  full 100-point score series persisted (honest "no detections" view).
- `e2e_labeled.csv` (1 500 rows): robust-z-score run detected 15 anomalies
  (1.0 %), all 15 events aligned to dataset row indices, severity counts
  CRITICAL 15, ground-truth markers preserved in the 217-point downsampled
  series, recommendation switched to sensor+anomaly overlays.
- `npm run build` succeeds (tsc + vite).

### Tests
New `tests/test_chart_engine.py` (sensor summaries, scale detection,
spike/drift ranking, downsampling preservation, score-series building with
row offsets, all recommendation branches, and HTTP-level visualization /
run-scores / dataset-filtered run-list endpoints incl. legacy runs without
score series) plus single-class label detection in `tests/test_data_quality.py`.
