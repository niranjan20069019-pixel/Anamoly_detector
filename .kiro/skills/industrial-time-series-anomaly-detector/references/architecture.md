# Architecture and Codebase Map

## Runtime

- Python 3.12.3 venv at `.venv/` (CPU torch, pandas 3.x, scikit-learn, FastAPI,
  SQLAlchemy async + aiosqlite, alembic).
- SQLite database `tsad.db` (models in `backend/app/models/database.py`,
  migrations `backend/alembic/versions/`).
- Frontend: React + Vite + Tailwind under `frontend/`; API client in
  `frontend/src/services/api.ts`.

## Data flow

1. **Upload** — `backend/app/api/routes/datasets.py` →
   `app/services/dataset_service.py` streams the file to `backend/uploads/`
   (1 MiB chunks, extension + size + LFS-pointer checks) and validates via
   `ml/src/data_loader.load_csv`.
2. **Load/validation** (`ml/src/data_loader.py`): timestamp alias resolution,
   coercion-parse of timestamps (invalid rows dropped and counted),
   chronological sort, duplicate timestamps resolved keep-last (counted),
   numeric feature discovery, label-column auto-detection, constant-column
   exclusion. Returns `LoadResult` with repair counters.
3. **Analysis run** — `POST /api/analysis` creates a pending `AnalysisRun` and
   enqueues a coroutine on `app/services/background_jobs.py` workers. Stages:
   validating → profiling → selecting_model → running_model →
   generating_results → complete, persisted for polling.
4. **Profiling/selection** — `ml/src/dataset_profiler.profile_dataset`
   (subsampled heavy stats above 50k rows) and
   `ml/src/model_selector.select_model` produce a compatibility-scored,
   explained choice; `ensemble` is chosen when the top two scores are close
   and cost allows.
5. **Model execution** — `app/services/ml_service.py` dispatches per algorithm;
   loads cached artifacts where they exist, otherwise trains and persists
   (model + scaler + metadata JSON), then predicts. Failures fall back to
   robust z-score with the reason recorded.
6. **Ensemble path** — `run_ensemble_detection` runs robust z-score,
   Isolation Forest, LSTM autoencoder, and USAD (random forest only when
   labels exist; LSTM forecasting only as an optional residual signal),
   aligns window- vs row-aligned outputs (front-trim to shortest), normalizes
   scores, calibrates the ensemble threshold on the earliest 60% reference
   period, and combines weighted score + agreement.
7. **Assessment/persistence** — `ml/src/anomaly_assessment.py` classifies each
   flagged row (NORMAL / WARNING / CRITICAL / SENSOR FAULT CANDIDATE) with
   confidence, responsible models, sensor attribution, and explanation;
   `AnalysisRun.metrics` stores profile, selection, per-model results, timing,
   and labeled evaluation (precision/recall/F1/false alarms per day) when a
   binary label column exists. `AnomalyEvent` rows persist details.
8. **Consumption** — dashboard, anomalies, charts, models, and report download
   endpoints (`/api/reports/...`) read persisted results only; no page
   fabricates numbers.

## Model contracts

Every detector returns at minimum: `algorithm`, `timestamps`, `scores`,
`flags`, `threshold`, `n_anomalies`, and `events` (flagged rows with score and
threshold). Adapters additionally support save/load and metadata paths. Deep
models additionally return `window_size`/`n_windows` and operate on windowed
scaled tensors produced by `ml/src/windowing.make_windows`
(`sliding_window_view`, zero-copy before float32 copy) from scaler-transformed
features.

## Where to change what

- CSV parsing/validation policy: `ml/src/data_loader.py` + upload checks in
  `backend/app/services/dataset_service.py`.
- Splits, imputation, scaler: `ml/src/preprocessing.py`.
- Windows: `ml/src/windowing.py`.
- Statistical baseline and detectors: `robust_zscore_detector_package/`,
  `ml/src/isolation_forest.py`, `ml/src/model.py` + `train.py` + `predict.py`,
  `ml/src/usad.py`.
- Thresholds/metrics: `ml/src/threshold.py`, `ml/src/evaluate.py`.
- Selection/profiling: `ml/src/dataset_profiler.py`, `ml/src/model_selector.py`.
- Ensemble and severity: `ml/src/ensemble.py`, `ml/src/anomaly_assessment.py`.
- Orchestration/API: `backend/app/services/*.py`, `backend/app/api/routes/*.py`.
- Frontend surfaces: `frontend/src/pages/*.tsx`, `frontend/src/services/api.ts`,
  `frontend/src/types/index.ts`.
- Tests: `tests/test_preprocessing.py`, `tests/test_model.py`,
  `tests/test_integration.py`, `tests/test_data_quality.py`.
- Benchmarks: `benchmarks/run_benchmarks.py`.
