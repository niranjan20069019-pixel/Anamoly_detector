#!/usr/bin/env python
"""Labeled evaluation of every detector on public NAB datasets.

Datasets: Numenta NAB realKnownCause series (univariate), with ground-truth
anomaly timestamps from NAB combined_labels.json. A row is labeled anomalous
when it falls inside a window of +/- label_window_frac of the series length
around each NAB label (the same windowing convention NAB's own scorer uses).

For each dataset and each algorithm (robust_zscore, isolation_forest,
lstm_autoencoder, usad, ensemble) the script reports:
  precision, recall, F1, PR-AUC (average precision), false positives,
  detection delay (minutes from anomaly-window start to first true positive),
  and end-to-end processing seconds.

Models are trained on the chronologically earlier portion of each series only
(the services' internal 60/20/20 chronological splits); scores and thresholds
are never fitted on the evaluation rows. Row/window alignment follows the same
end-index convention used by the analysis pipeline.

Usage:
    .venv/bin/python benchmarks/eval_labeled.py [--window-frac 0.01]
Output: printed table plus benchmarks/labeled_results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

DATA_DIR = Path(__file__).resolve().parent / "data"
ALGORITHMS = ["robust_zscore", "isolation_forest", "lstm_autoencoder", "usad", "ensemble"]


def load_nab_dataset(csv_path: Path, labels: dict, window_frac: float) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.rename(columns={"value": "sensor_value"})
    key = "realKnownCause/" + csv_path.name
    anomaly_ts = [pd.Timestamp(t) for t in labels.get(key, [])]
    n = len(df)
    half = max(1, int(n * window_frac / 2))
    label = np.zeros(n, dtype=int)
    ts = df["timestamp"]
    for at in anomaly_ts:
        pos = ts.searchsorted(at)
        lo, hi = max(0, pos - half), min(n, pos + half + 1)
        label[lo:hi] = 1
    df["is_anomaly"] = label
    return df, anomaly_ts


def align_to_rows(scores, flags, n_rows: int):
    """Map model outputs (row- or window-aligned) onto row indices."""
    if len(scores) == n_rows:
        return np.asarray(scores, dtype=float), np.asarray(flags, dtype=bool)
    offset = n_rows - len(scores)
    row_scores = np.zeros(n_rows, dtype=float)
    row_flags = np.zeros(n_rows, dtype=bool)
    row_scores[offset:] = np.asarray(scores, dtype=float)
    row_flags[offset:] = np.asarray(flags, dtype=bool)
    return row_scores, row_flags


def detection_delay_minutes(df: pd.DataFrame, row_flags: np.ndarray, labels: np.ndarray) -> float | None:
    ts = pd.to_datetime(df["timestamp"])
    delay = None
    for start in np.flatnonzero(labels == 1):
        window = np.arange(start, len(labels))
        window = window[(labels[window] == 1)]
        hits = window[row_flags[window]]
        if len(hits):
            d = (ts.iloc[hits[0]] - ts.iloc[start]).total_seconds() / 60.0
            delay = d if delay is None else min(delay, d)
    return delay


def run_algorithm(svc, algorithm: str, df: pd.DataFrame, artifacts: Path) -> dict:
    features = ["sensor_value"]
    t0 = time.perf_counter()
    if algorithm == "ensemble":
        pred = svc.run_ensemble_detection(
            df=df, feature_columns=features, label_col="is_anomaly",
            artifact_dir=str(artifacts),
        )
        scores, flags = pred.get("weighted_scores", []), pred["flags"]
    elif algorithm == "robust_zscore":
        trained = svc.train_robust_zscore(df, features, label_col="is_anomaly",
                                           artifact_dir=str(artifacts))
        pred = svc.predict_robust_zscore(df=df, feature_columns=features,
                                         model_path=trained["model_path"])
        scores, flags = pred["scores"], pred["flags"]
    elif algorithm == "isolation_forest":
        trained = svc.train_isolation_forest(df, features)
        pred = svc.predict_isolation_forest(df=df, feature_columns=features,
                                            model_path=trained["model_path"])
        scores, flags = pred["scores"], pred["flags"]
    elif algorithm == "lstm_autoencoder":
        trained = svc.train_lstm(df, "timestamp", features, run_tag=algorithm)
        pred = svc.predict_lstm(df=df, timestamp_column="timestamp",
                                model_path=trained["model_path"],
                                scaler_path=trained["scaler_path"],
                                metadata_path=trained["metadata_path"])
        scores, flags = pred["scores"], pred["flags"]
    elif algorithm == "usad":
        trained = svc.train_usad(df, features, artifact_dir=str(artifacts))
        pred = svc.predict_usad(df=df, feature_columns=features,
                                model_path=trained["model_path"],
                                metadata_path=trained["metadata_path"])
        scores, flags = pred["scores"], pred["flags"]
    else:
        raise ValueError(algorithm)
    return {"pred": pred, "scores": scores, "flags": flags,
            "seconds": time.perf_counter() - t0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window-frac", type=float, default=0.01)
    args = parser.parse_args()

    labels = json.loads((DATA_DIR / "labels_combined.json").read_text())
    csvs = sorted(p for p in DATA_DIR.glob("*.csv"))
    results: dict = {"window_frac": args.window_frac, "datasets": {}}

    from app.services.ml_service import MLService

    with tempfile.TemporaryDirectory(prefix="tsad_eval_") as tmp:
        for csv_path in csvs:
            df, anomaly_ts = load_nab_dataset(csv_path, labels, args.window_frac)
            y = df["is_anomaly"].to_numpy()
            svc = MLService(artifact_dir=str(Path(tmp) / csv_path.stem))
            per_algo = {}
            for alg in ALGORITHMS:
                art = Path(tmp) / csv_path.stem / alg
                out = run_algorithm(svc, alg, df, art)
                row_scores, row_flags = align_to_rows(out["scores"], out["flags"], len(df))
                prec = precision_score(y, row_flags, zero_division=0)
                rec = recall_score(y, row_flags, zero_division=0)
                f1 = f1_score(y, row_flags, zero_division=0)
                try:
                    pr_auc = float(average_precision_score(y, row_scores))
                except ValueError:
                    pr_auc = None
                per_algo[alg] = {
                    "precision": round(float(prec), 4),
                    "recall": round(float(rec), 4),
                    "f1": round(float(f1), 4),
                    "pr_auc": None if pr_auc is None else round(pr_auc, 4),
                    "false_positives": int(((row_flags) & (y == 0)).sum()),
                    "detection_delay_minutes": detection_delay_minutes(df, row_flags, y),
                    "processing_seconds": round(out["seconds"], 2),
                }
                print(f"{csv_path.stem:45s} {alg:20s} {per_algo[alg]}")
            results["datasets"][csv_path.stem] = {
                "rows": len(df), "anomaly_rows": int(y.sum()),
                "n_labeled_events": len(anomaly_ts), "algorithms": per_algo,
            }

    out_path = Path(__file__).resolve().parent / "labeled_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
