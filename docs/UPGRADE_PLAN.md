# Persistent Upgrade Plan — checkbox tracking

Legend: [x] completed and verified this session, [~] in progress, [ ] not started.

## Phase 1 — Environment and codebase inspection
- [x] Project structure, venv (3.12.3), deps, resources (12 CPU / 15 GB RAM), git status captured; uncommitted work preserved (no resets/force ops).
- [x] Single architecture inspection saved to `docs/ARCHITECTURE.md`.

## Phase 2 — Reference repositories
- [x] Cloned to `~/kiro-ml-references`: Merlion (pre-existing), darts, Orion, Anomaly-Detection-in-Time-Series-Data, pyod, tsai (darts retry succeeded).
- [x] Verified clones and local git cleanliness (Merlion clean worktree).
- [x] READMEs/dependency constraints read only where relevant (no bulk context loading).
- [x] Reference index written: `~/kiro-ml-references/REFERENCE_INDEX.md` (roles, compatibility facts: Merlion numpy<2 archived; Orion py<3.12; darts py>=3.11/torch>=2.6).

## Phase 3 — Predictive maintenance skill
- [x] Installed at `~/.kiro/skills/predictive-maintenance`; repo ships a native Kiro-format `SKILL.md` (name matches folder) + `references/` + `scripts/`.
- [x] Dependency review: base deps already satisfied by project venv; heavy optional extras intentionally not installed (documented in reference index).
- [x] Recognition verified via the Kiro skill catalogue (skill listed and loadable as `skill::predictive-maintenance`).

## Phase 4 — Project-specific Kiro skill
- [x] Created `.kiro/skills/industrial-time-series-anomaly-detector/SKILL.md` (+ `references/architecture.md`, `references/workflow.md`) and workspace steering `.kiro/steering/anomaly-detector.md`.
- [x] Skill recognized by Kiro (catalogue lists `skill::industrial-time-series-anomaly-detector`; loaded and active this session).

## Phase 5 — Application upgrades
### A. CSV processing
- [x] Streamed upload with early rejection (size/LFS/CSV sniffing) — pre-existing, verified.
- [x] Invalid/missing timestamp rows dropped and counted (was: upload rejected).
- [x] Duplicate timestamps resolved keep-last with counters (was: upload rejected).
- [x] Constant sensor columns excluded from feature schema and reported.
- [x] Row/window alignment contract verified across all models.
### B. Model engine
- [x] Robust z-score, Isolation Forest, LSTM autoencoder, USAD preserved; contracts kept.
- [x] USAD scaler persisted at training and reused at inference (removed inference-time re-fit leakage).
- [x] LSTM canonical ensemble scaler artifact (`scaler_ensemble.joblib`) written by every training path so ensemble runs reuse artifacts instead of retraining.
- [x] Random Forest single-class chronological split now reported unavailable with explicit reason (no degenerate classifier), and predict_proba shape guard plus score-vector fix applied (focused tests pass).
- [x] Ensemble artifact staleness fallbacks: mismatched LSTM/USAD/IF artifacts now trigger retraining instead of silently disabling the model.
### C. Automatic model selection
- [x] Profiler + compatibility-scored selector with explanations, fallbacks, and ensemble recommendation (verified live: auto → isolation_forest, score 95/100).
### D. Ensemble engine
- [x] Length-alignment fix for threshold calibration (previously crashed and silently fell back to 0.5).
- [x] Threshold calibrated on the earliest 60% reference period (percentile 95).
- [x] Assessment hot loop vectorized (per-sensor median/MAD precomputed once).
### E. Performance
- [x] Vectorized windowing verified vs naive loop (5–11x).
- [x] Training-window cap (4000 evenly spaced) for LSTM/USAD training; validation windows kept full for threshold calibration.
- [x] Benchmarks harness `benchmarks/run_benchmarks.py` + results JSON.
- [x] Final benchmark numbers captured (`benchmarks/results.json`): CSV 5k/50k load 0.012/0.044 s; windowing 4.8–11.6x vs naive loop; ensemble full analysis 0.68–0.94 s with artifacts present (≈58 s from an empty artifact directory).
### F. Dashboard fidelity
- [x] Anomaly event timestamps now persist dataset timestamps for row-aligned models (was wall-clock).
- [x] Single-model severity classification now uses score/threshold ratio with top-decile CRITICAL band (was uniformly WARNING).
- [~] Ensemble API run verification completing (run id 29 in flight).
### Final verification wrap-up
- [x] Ensemble API run: all four detectors available (RF honestly unavailable — single-class training split), labeled precision 0.833 / recall 1.0 / F1 0.909, severity mix CRITICAL/SENSOR FAULT CANDIDATE/WARNING, dataset-true timestamps, completion in ≈15 s.
### G. Reliability
- [x] Duplicate-run guard, staged progress polling, model fallback path, report endpoints verified over HTTP.

## Phase 6 — Testing and benchmarking
- [x] `tests/` suites: preprocessing, model, integration (upload/invalid/duplicates/labels/model formats/API/reports), plus new `tests/test_data_quality.py` (duplicates, invalid timestamps, constant columns, USAD scaler round trip, ensemble calibration).
- [x] Labeled public-dataset evaluation harness `benchmarks/eval_labeled.py` on NAB realKnownCause series (ground-truth labels) producing precision/recall/F1/PR-AUC/false positives/detection delay/processing time per model.
- [x] Full suite green after all fixes: 97 passed, 1 benign sklearn warning (~13.6 s).
- [x] Ensemble API run verified: labeled precision/recall/F1 = 1.0 on injected anomalies; per-model availability surfaced; severity mix CRITICAL + SENSOR FAULT CANDIDATE; stale-LSTM-artifact retrain fallback added after it was observed disabling the model.

## Phase 7 — Final verification
- [x] Backend boots; health OK; upload/preview/inspect/auto-analysis/status/anomalies/dashboard/report downloads verified over HTTP.
- [x] Frontend production build succeeds (Vite).
- [x] Final report written: `docs/UPGRADE_REPORT.md` (repositories, skills, files, fixes, benchmarks, labeled evaluation, HTTP verification, limitations, run commands) plus chat summary.
