#!/usr/bin/env python
"""Performance benchmarks for the anomaly detection platform.

Measures the actual hot paths reported as slow in production use:
- CSV parsing/validation (ml.src.data_loader.load_csv)
- Sliding-window generation (vectorized vs naive loop)
- Per-model training and CPU inference (robust z-score, Isolation Forest,
  LSTM autoencoder, USAD)
- Ensemble run cold (trains and persists artifacts) vs warm (reuses them)
- Peak memory (tracemalloc) for load/window/pipeline stages

Usage:
    .venv/bin/python benchmarks/run_benchmarks.py [--rows 5000 50000]
Results are printed and written to benchmarks/results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

FEATURES = ["temperature", "pressure", "flow"]


def build_csv(path: Path, n_rows: int, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n_rows, freq="10s"),
        "temperature": rng.normal(70, 5, n_rows),
        "pressure": rng.normal(1013, 10, n_rows),
        "flow": rng.normal(45, 3, n_rows),
    })
    # Inject anomalies in the last 20% so detectors have something to find.
    start = int(n_rows * 0.8)
    idx = rng.choice(np.arange(start, n_rows), size=max(1, n_rows // 200), replace=False)
    df.loc[idx, "temperature"] = 160.0
    df.loc[idx, "pressure"] = 880.0
    df.to_csv(path, index=False)
    return path


def bench_load(path: Path) -> dict:
    from ml.src.data_loader import load_csv

    t0 = time.perf_counter()
    tracemalloc.start()
    result = load_csv(str(path))
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - t0
    assert result.is_valid, result.error_messages
    return {
        "rows": result.row_count,
        "seconds": round(elapsed, 4),
        "rows_per_second": int(result.row_count / max(elapsed, 1e-9)),
        "peak_memory_mb": round(peak / (1024 * 1024), 2),
    }


def bench_windowing(values: np.ndarray) -> dict:
    from ml.src.windowing import make_windows

    n_rows, n_features = values.shape
    ws = 30

    t0 = time.perf_counter()
    vec = make_windows(values, window_size=ws, stride=1)
    vec_seconds = time.perf_counter() - t0

    # Naive Python-loop window construction (the pre-optimization approach).
    t0 = time.perf_counter()
    naive = np.empty((n_rows - ws + 1, ws, n_features), dtype=np.float32)
    for i in range(n_rows - ws + 1):
        naive[i] = values[i : i + ws]
    naive_seconds = time.perf_counter() - t0

    assert np.allclose(vec.windows, naive.astype(np.float32))
    return {
        "rows": int(n_rows),
        "windows": int(vec.windows.shape[0]),
        "vectorized_seconds": round(vec_seconds, 4),
        "naive_loop_seconds": round(naive_seconds, 4),
        "speedup": round(naive_seconds / max(vec_seconds, 1e-9), 1),
    }


def bench_models(df: pd.DataFrame, artifact_dir: Path) -> dict:
    from app.services.ml_service import MLService

    svc = MLService(artifact_dir=str(artifact_dir))
    out: dict = {}

    t0 = time.perf_counter()
    svc.train_robust_zscore(df, FEATURES)
    svc.predict_robust_zscore(df=df, feature_columns=FEATURES,
                              model_path=str(artifact_dir / "robust_zscore_baseline.json"))
    out["robust_zscore_train_predict_seconds"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    trained = svc.train_isolation_forest(df, FEATURES)
    svc.predict_isolation_forest(df=df, feature_columns=FEATURES,
                                 model_path=trained["model_path"])
    out["isolation_forest_train_predict_seconds"] = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    lstm_trained = svc.train_lstm(df, "timestamp", FEATURES, run_tag="bench")
    lstm_pred = svc.predict_lstm(
        df=df, timestamp_column="timestamp",
        model_path=lstm_trained["model_path"],
        scaler_path=lstm_trained["scaler_path"],
        metadata_path=lstm_trained["metadata_path"],
    )
    out["lstm_train_seconds"] = round(time.perf_counter() - t0, 4)
    out["lstm_inference_seconds"] = lstm_pred.get("inference_time_seconds")
    out["lstm_windows_scored"] = lstm_pred.get("n_windows")

    t0 = time.perf_counter()
    usad_trained = svc.train_usad(df, FEATURES, artifact_dir=str(artifact_dir))
    t_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    usad_pred = svc.predict_usad(
        df=df, feature_columns=FEATURES,
        model_path=usad_trained["model_path"],
        metadata_path=usad_trained["metadata_path"],
    )
    out["usad_train_seconds"] = round(t_train, 4)
    out["usad_inference_seconds"] = round(time.perf_counter() - t0, 4)
    out["usad_windows_scored"] = usad_pred.get("n_windows")
    return out


def bench_ensemble(df: pd.DataFrame, artifact_dir: Path) -> dict:
    from app.services.ml_service import MLService

    svc = MLService(artifact_dir=str(artifact_dir))

    t0 = time.perf_counter()
    cold = svc.run_ensemble_detection(df=df, feature_columns=FEATURES,
                                      artifact_dir=str(artifact_dir))
    cold_seconds = time.perf_counter() - t0

    # Two warm runs; report the faster one so one-off scheduling noise does not
    # misrepresent artifact reuse.
    warm_seconds = []
    warm = cold
    for _ in range(2):
        t0 = time.perf_counter()
        warm = svc.run_ensemble_detection(df=df, feature_columns=FEATURES,
                                          artifact_dir=str(artifact_dir))
        warm_seconds.append(time.perf_counter() - t0)

    return {
        "cold_train_and_score_seconds": round(cold_seconds, 3),
        "warm_artifact_reuse_seconds": round(min(warm_seconds), 3),
        "reuse_speedup": round(cold_seconds / max(min(warm_seconds), 1e-9), 1),
        "cold_anomalies": cold["n_anomalies"],
        "warm_anomalies": warm["n_anomalies"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", default=[5000, 50000])
    args = parser.parse_args()

    results: dict = {"rows_benchmarks": {}, "generated_at_utc": pd.Timestamp.utcnow().isoformat()}

    with tempfile.TemporaryDirectory(prefix="tsad_bench_") as tmp:
        tmp = Path(tmp)
        for n_rows in args.rows:
            entry: dict = {"rows": n_rows}
            csv_path = build_csv(tmp / f"bench_{n_rows}.csv", n_rows)

            entry["csv_load"] = bench_load(csv_path)
            df = pd.read_csv(csv_path)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            values = df[FEATURES].values.astype(np.float32)
            entry["windowing"] = bench_windowing(values)

            if n_rows == args.rows[0]:
                art = tmp / f"artifacts_{n_rows}"
                entry["models"] = bench_models(df, art)
                entry["ensemble"] = bench_ensemble(df, art)
                # Peak-memory probe around a warm ensemble run (timings above
                # are measured without tracemalloc, which distorts torch loops).
                tracemalloc.start()
                try:
                    from app.services.ml_service import MLService as _MLS
                    svc = _MLS(artifact_dir=str(art))
                    svc.run_ensemble_detection(df=df, feature_columns=FEATURES,
                                                artifact_dir=str(art))
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                entry["ensemble"]["peak_memory_mb"] = round(peak / (1024 * 1024), 2)

            results["rows_benchmarks"][str(n_rows)] = entry

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
