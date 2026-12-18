# Stage-by-Stage Workflow

## Commands

- Backend: `./start.sh` or `cd backend && ../../.venv/bin/uvicorn app.main:app --reload --port 8000`
  (run from `backend/`; `PYTHONPATH=..:../backend`).
- Frontend dev: `cd frontend && npm run dev`; production build: `npm run build`.
- Tests: `.venv/bin/python -m pytest tests -q`.
- Benchmarks: `.venv/bin/python benchmarks/run_benchmarks.py [--rows 5000 50000 200000]`.

## Stage details

### Inspect
Read the whole path your change touches, plus `tests/`. Confirm the current
 behaviour with a quick repro (small synthetic CSV) before editing.

### Plan
List files to change, expected API/schema compatibility, and regression risks.
Flag any change that alters response shapes consumed by `frontend/src/types`.

### Implement
Follow the standards in SKILL.md. Keep result objects as dataclasses in `ml/`
and plain dicts at service boundaries. Prefer additive fields over renames.

### Test
- Every new behaviour gets a test in `tests/` (unit-level where possible;
  HTTP-level via the FastAPI TestClient pattern used in
  `tests/test_integration.py`).
- Edge cases to cover by habit: empty/invalid CSV, missing timestamp column,
  invalid timestamps, duplicates, univariate single sensor, multivariate,
  constant column, tiny datasets (< window size), labeled vs unlabeled data.
- Model save/load round trips must be asserted for artifacts you touch.

### Benchmark
Run `benchmarks/run_benchmarks.py` before and after performance-relevant
changes. It reports CSV load time, vectorized vs loop windowing, LSTM training
and inference timing, ensemble reuse timing, and peak memory via tracemalloc.
Record the numbers; treat unmeasured speedup claims as unfinished work.

### Optimize
Only measured bottlenecks. Existing levers: streamed upload, vectorized
windowing, batched inference, artifact/model caches, subsampled profiling,
background jobs with stage progress, per-run artifact reuse instead of
retraining.

### Verify
1. `pytest tests -q` green.
2. Backend starts; `GET /api/health` ok.
3. Upload a CSV via `POST /api/datasets`; preview/inspect endpoints return
   schema info.
4. `POST /api/analysis` with `algorithm=auto`; poll status until complete;
   confirm `metrics.model_selection`, anomaly count, timing, and evaluation
   (when labels exist).
5. Run each explicit algorithm once (robust_zscore, isolation_forest,
   lstm_autoencoder, usad, ensemble).
6. Download the anomaly CSV and summary JSON reports.
7. Frontend builds (`npm run build`) and the dashboard renders run results.
