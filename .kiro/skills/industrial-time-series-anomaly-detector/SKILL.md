---
name: industrial-time-series-anomaly-detector
description: "Build, debug, benchmark, and extend the industrial time-series anomaly detection platform in this workspace (FastAPI backend, React frontend, ml/ model engine with Robust Z-Score, Isolation Forest, LSTM Autoencoder, USAD, ensemble and auto model selection). Use for any change to CSV upload/validation, preprocessing, sliding windows, model training or inference, threshold calibration, ensemble scoring, severity classification, sensor-fault detection, analysis APIs, dashboard results, performance optimization, or tests of the anomaly detector."
license: MIT
compatibility: Python 3.12 venv (.venv), CPU-only PyTorch, pandas 3.x, scikit-learn, FastAPI, React/Vite frontend.
metadata:
  project: Time Series Anomaly Detector
  version: 2.0
---

# Industrial Time-Series Anomaly Detector — Engineering Skill

Work on the anomaly detection platform following the domain knowledge,
architecture map, and workflow in this skill. Read `references/architecture.md`
before touching model or service code, and `references/workflow.md` for the
stage-by-stage procedure including benchmarks and reference repositories.

## Domain knowledge

- Industrial sensor time series: regularly or irregularly sampled univariate
  or multivariate signals (temperature, pressure, flow, vibration). Timestamps
  must be parsed, sorted ascending, and unique after cleaning.
- Univariate detection: robust per-signal statistics (median/MAD modified
  z-score). Multivariate detection: joint feature-space methods (Isolation
  Forest, reconstruction models over sliding windows).
- Preprocessing: small missing gaps interpolated linearly, large gaps
  forward/backward filled; constant sensor columns excluded from features;
  duplicate timestamps resolved keep-last and counted; invalid-timestamp rows
  dropped and counted.
- Predictive maintenance context: anomaly detection flags abnormal process
  behaviour; it never diagnoses equipment failure without validated evidence.
- Sensor faults vs process anomalies: stuck/constant readings and persistent
  missing data raise "SENSOR FAULT CANDIDATE" classifications, distinct from
  WARNING/CRITICAL statistical anomalies.
- Anomaly scoring and severity: raw model scores are not probabilities.
  Ensemble scores are normalized to [0,1]; severity bands (WARNING at >= 0.40,
  CRITICAL at >= 0.70 with model agreement) are documented heuristics.
- Data drift: thresholds are calibrated per dataset from a normal reference
  period; recalibrate on drift rather than reusing stale thresholds silently.

## Existing model architecture (do not replace casually)

1. **Robust Z-Score** — `robust_zscore_detector_package/model/robust_zscore.py`,
   registered via `ml/src/robust_zscore_adapter.py`; median/MAD baseline saved
   as JSON.
2. **Isolation Forest** — `ml/src/isolation_forest.py`; sklearn model
   persisted with joblib; score normalization handled at ensemble level.
3. **LSTM Autoencoder** — `ml/src/model.py`, trained by `ml/src/train.py`,
   inference in `ml/src/predict.py`; window MSE reconstruction error is the
   score; threshold from validation percentile.
4. **USAD** — `ml/src/usad.py`; encoder + two decoders with two-phase
   (reconstruction then adversarial) training; score combines both decoder
   reconstruction errors; training persists a scaler reused at inference.
5. **Ensemble** — `ml/src/ensemble.py`; per-model min-max/percentile
   normalization, weighted score, agreement counting, threshold calibrated on
   the reference (training) portion of the series.
6. **Auto selection** — `ml/src/dataset_profiler.py` profiles the dataset;
   `ml/src/model_selector.py` scores model compatibility and explains the
   choice. Scores are compatibility estimates, never accuracy claims.

Supporting contracts: adapters in `ml/src/model_adapter.py`,
`random_forest_adapter.py`, `lstm_forecasting_adapter.py`; assessments in
`ml/src/anomaly_assessment.py`; metrics in `ml/src/evaluate.py`; windowing in
`ml/src/windowing.py`; thresholds in `ml/src/threshold.py`.

Backend orchestration: `backend/app/services/` (`dataset_service.py` upload and
validation, `analysis_service.py` staged async pipeline with progress,
`ml_service.py` training/inference/ensemble bridge, `anomaly_service.py`,
`dashboard_service.py`, `background_jobs.py` thread pool). Routes under
`backend/app/api/routes/`. Frontend pages under `frontend/src/pages/`.

## Engineering standards

- Modular model interfaces: every detector implements the adapter contract
  (train/predict/save/load returning timestamps, scores, flags, threshold,
  n_anomalies, events). New models must register through `model_adapter.py`.
- Reliable preprocessing and chronological splits only: 60/20/20 train/val/test
  in time order, scaler fitted on training data only.
- Prevent data leakage: never fit scalers or calibrate thresholds on test or
  inference data; never train on the evaluation segment; labels are never
  input features.
- Separate training and inference paths; persist model, scaler, metadata
  (feature schema, window size, threshold) together and version them.
- Reproducible evaluation: fixed seeds, chronological splits, labeled metrics
  (precision, recall, F1, false alarms per day) only when ground truth exists;
  otherwise report detection statistics and limitations explicitly.
- Efficiency: vectorized windowing (`sliding_window_view`), batched torch
  inference, artifact caching to avoid retraining per request, streamed CSV
  upload, subsampled profiling for large datasets. Avoid loading or training
  multiple deep models simultaneously when memory-bound.
- Error handling and logging: model failures degrade to documented fallbacks
  (robust z-score) and are recorded in run metrics; never crash the API.
- API performance: long analyses run as background jobs with stage progress;
  responses stay small; polling endpoints remain cheap.
- Automated tests: `tests/` must stay green for every change; add tests for
  new behaviour (see workflow reference).
- Maintainable production code: typed dataclasses for results, explicit
  error messages, no dead experiment code left in service layers.

## Workflow

Inspect → Plan → Implement → Test → Benchmark → Optimize → Verify.

1. **Inspect**: read the relevant modules end-to-end (loader → preprocessing →
   windowing → model → threshold → ensemble → service → route → page) plus
   `tests/`.
2. **Plan**: state the change, the files touched, and the risk of regression.
3. **Implement** minimal, standard-compliant changes; preserve existing
   functional components and API compatibility.
4. **Test**: run `.venv/bin/python -m pytest tests -q`; add focused tests for
   new behaviour and edge cases (duplicates, invalid timestamps, constant
   columns, univariate and multivariate inputs, save/load round trips).
5. **Benchmark**: use `benchmarks/run_benchmarks.py` before/after changes
   affecting CSV parsing, windowing, training, or inference; record numbers in
   the run report. Do not report improvements without measurements.
6. **Optimize** only measured bottlenecks; prefer vectorization, batching,
   caching, and artifact reuse over new infrastructure.
7. **Verify**: run backend and frontend, exercise upload → analysis → results
   → download end to end, and confirm no regression in existing features.

When implementing detector features, scoring, benchmarking, or sensor-fault
logic, consult the cloned references indexed in
`~/kiro-ml-references/REFERENCE_INDEX.md` (Merlion, Darts, Orion, PyOD, tsai,
and a compact PyTorch pipeline repo) and the predictive-maintenance skill at
`~/.kiro/skills/predictive-maintenance` for proven patterns. Reference repos
are read-only; never install their dependencies into the project venv.
