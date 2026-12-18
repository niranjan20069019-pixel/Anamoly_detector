# Anomaly Detector Project Steering

This workspace is the industrial time-series anomaly detection platform.
For any work on its backend, ML engine, frontend, tests, or performance, follow
the project skill `.kiro/skills/industrial-time-series-anomaly-detector/SKILL.md`
(including its `references/architecture.md` and `references/workflow.md`).

Key non-negotiables:

- Preserve the existing models (robust z-score, Isolation Forest, LSTM
  autoencoder, USAD) and their adapter contracts; extend rather than replace.
- Chronological splits only; scalers and thresholds are fitted/calibrated on
  training/reference data only.
- Never claim accuracy without ground-truth labels; use compatibility-based
  selection with documented limitations for unlabeled uploads.
- Keep `tests/` green and add coverage for new behaviour; benchmark before and
  after performance changes (`benchmarks/run_benchmarks.py`).
- Reference repositories live under `~/kiro-ml-references` (index:
  `REFERENCE_INDEX.md`) and are read-only; never install their dependency
  sets into `.venv`.
- Preserve uncommitted local work; never reset or force-push this repository.
