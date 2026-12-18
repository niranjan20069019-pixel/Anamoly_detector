# Architecture Report (single inspection, 2026-12-18)

## Stack
Python 3.12.3 venv (`.venv/`): FastAPI 0.165, SQLAlchemy async + SQLite (`tsad.db`,
alembic migrations in `backend/alembic`), pandas 3.1.2, scikit-learn 1.9.1,
torch 2.15 CPU. Frontend: React + Vite + Tailwind (`frontend/`), API client
`frontend/src/services/api.ts`.

## Layers
- **Ingestion** — `backend/app/api/routes/datasets.py` →
  `app/services/dataset_service.py`: streamed multipart upload (1 MiB chunks,
  extension/size/Git-LFS-pointer checks) into `backend/uploads/`, then
  validation by `ml/src/data_loader.load_csv` (timestamp alias resolution,
  coercion parsing, invalid-row dropping, sort, duplicate keep-last resolution,
  constant-column exclusion, label auto-detection).
- **ML engine** (`ml/src/`): `preprocessing.py` (imputation + 60/20/20
  chronological split + train-only scaler), `windowing.py`
  (`sliding_window_view` windows mapped to end timestamps), adapters
  (`model_adapter.py`, `robust_zscore_adapter.py`, `random_forest_adapter.py`,
  `lstm_forecasting_adapter.py`), detectors (`robust_zscore_detector_package`,
  `isolation_forest.py`, `model.py`+`train.py`+`predict.py` LSTM autoencoder,
  `usad.py`), `threshold.py` (percentile calibration),
  `dataset_profiler.py` + `model_selector.py` (compatibility-scored auto
  selection), `ensemble.py` (normalized weighted scores + agreement +
  reference-period threshold calibration), `anomaly_assessment.py`
  (NORMAL/WARNING/CRITICAL/SENSOR FAULT CANDIDATE with confidence and
  explanations), `evaluate.py` (labeled precision/recall/F1/false alarms per
  day).
- **Orchestration** — `backend/app/services/analysis_service.py`: staged
  background pipeline (validating → profiling → selecting_model →
  running_model → generating_results → complete) executed on
  `background_jobs.py` worker threads; run metrics persist profile, selection,
  per-model results, timing, and labeled evaluation.
- **Consumption** — routes: datasets (upload/list/preview/inspect/delete),
  analysis (start/status/list/detail/forecast), anomalies (paginated events),
  dashboard stats, models status/metrics, reports (anomalies CSV, summary JSON,
  per-model CSV). Frontend pages: Landing, Upload, Analysis, Dashboard,
  Anomalies, Charts, Models.

## Key contracts
- Detector output dict: `algorithm, timestamps, scores, flags, threshold,
  n_anomalies, events` (+ `window_size`, `n_windows`, `inference_time_seconds`
  for deep models).
- Artifacts persisted together: model weights + scaler + metadata JSON
  (feature schema, window size, threshold, scaler path); reused across runs via
  canonical filenames and an in-process model cache.
- Window-aligned outputs map to row end-indices; row-aligned models emit one
  output per row; ensemble aligns by front-trimming to the shortest length.

## Data-integrity rules
Chronological splits only; scaler/threshold fitted on training or reference
data only; labels never used as features; unlabeled runs never report accuracy;
duplicate/invalid timestamps and constant columns repaired with counters
recorded in `LoadResult`.
