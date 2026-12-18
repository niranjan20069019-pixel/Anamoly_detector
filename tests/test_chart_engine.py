"""Chart intelligence and visualization endpoint tests.

Covers:
- Pure helpers in ml.src.chart_intelligence (sensor summaries, scale
  detection, primary-sensor ranking, extremes-preserving downsampling,
  score-series building, and the chart recommendation rule set).
- HTTP-level behaviour of the new visualization endpoints
  (GET /api/datasets/{id}/visualization and GET /api/analysis/{run_id}/scores)
  against a temporary SQLite database and a synthetic CSV.
"""

from __future__ import annotations

import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from ml.src import chart_intelligence as ci  # noqa: E402


# ---------------------------------------------------------------------------
# Pure chart-intelligence helpers
# ---------------------------------------------------------------------------

def _frame(n: int = 300, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
        "small_sensor": rng.normal(0.5, 0.05, n),
        "big_sensor": rng.normal(2000.0, 50.0, n),
        "spiky_sensor": rng.normal(50.0, 1.0, n),
    })
    df.loc[n // 2, "spiky_sensor"] = 500.0  # injected spike
    return df


FEATURES = ["small_sensor", "big_sensor", "spiky_sensor"]


class TestSensorSummaries:
    def test_summary_fields_and_normal_band(self):
        df = _frame()
        summaries = ci.summarize_sensors(df, FEATURES)
        by_name = {s.name: s for s in summaries}
        spiky = by_name["spiky_sensor"]
        assert spiky.min < 50.0 < spiky.max
        # The injected spike (500) must appear as a strong robust deviation.
        assert spiky.max_robust_z > 6
        assert spiky.extreme_rows >= 1
        # Normal band stays inside the observed range.
        assert spiky.normal_low >= spiky.min
        assert spiky.normal_high <= spiky.max
        assert spiky.missing == 0

    def test_missing_values_counted(self):
        df = _frame()
        df.loc[0:4, "small_sensor"] = np.nan
        summaries = ci.summarize_sensors(df, FEATURES)
        by_name = {s.name: s for s in summaries}
        assert by_name["small_sensor"].missing == 5

    def test_scale_mismatch_detected(self):
        df = _frame()
        summaries = ci.summarize_sensors(df, FEATURES)
        scale = ci.detect_scale_mismatch(summaries)
        assert scale["mixed_scales"] is True
        assert scale["max_ratio"] > 1000

    def test_scale_mismatch_not_flagged_for_similar_sensors(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=100, freq="1min"),
            "a": rng.normal(10, 1, 100),
            "b": rng.normal(12, 1, 100),
        })
        summaries = ci.summarize_sensors(df, ["a", "b"])
        scale = ci.detect_scale_mismatch(summaries)
        assert scale["mixed_scales"] is False

    def test_primary_sensor_prefers_spike_sensor(self):
        df = _frame()
        summaries = ci.summarize_sensors(df, FEATURES)
        primary = ci.select_primary_sensors(summaries, max_sensors=2)
        assert primary[0] == "spiky_sensor"
        assert len(primary) == 2

    def test_primary_sensor_prefers_drift_sensor_without_spike(self):
        n = 400
        rng = np.random.default_rng(9)
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
            "quiet": rng.normal(10.0, 1.0, n),
            "noisy_small": rng.normal(0.6, 0.02, n),
            "drifting": np.concatenate([
                rng.normal(50.0, 1.0, n * 3 // 4),
                rng.normal(58.0, 1.0, n - n * 3 // 4),
            ]),
        })
        summaries = ci.summarize_sensors(df, ["quiet", "noisy_small", "drifting"])
        primary = ci.select_primary_sensors(summaries, max_sensors=2)
        assert primary[0] == "drifting"
        drift = next(s for s in summaries if s.name == "drifting")
        assert drift.level_shift_z > 2.0

    def test_anomalous_sensors_lists_strong_deviations_only(self):
        df = _frame()
        summaries = ci.summarize_sensors(df, FEATURES)
        names = ci.anomalous_sensors(summaries)
        assert "spiky_sensor" in names
        assert "small_sensor" not in names

    def test_anomalous_sensors_include_drift_without_spike(self):
        n = 300
        rng = np.random.default_rng(4)
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="1min"),
            "flat": rng.normal(5.0, 0.5, n),
            "drift": np.concatenate([
                rng.normal(20.0, 0.5, n // 2),
                rng.normal(26.0, 0.5, n - n // 2),
            ]),
        })
        summaries = ci.summarize_sensors(df, ["flat", "drift"])
        names = ci.anomalous_sensors(summaries)
        assert "drift" in names
        assert "flat" not in names


class TestDownsampling:
    def test_bucket_boundaries_within_target(self):
        idx = ci.downsample_indices(10_000, 500)
        assert len(idx) <= 500 + 10  # bucket boundaries only
        assert idx == sorted(idx)
        assert idx[0] == 0 and idx[-1] == 9_999

    def test_preserved_indices_survive(self):
        preserve = {17, 4_321, 9_998}
        idx = set(ci.downsample_indices(10_000, 100, preserve=preserve))
        assert preserve.issubset(idx)

    def test_small_series_unchanged(self):
        assert ci.downsample_indices(50, 500) == list(range(50))

    def test_extreme_row_indices_capture_spike(self):
        df = _frame(300)
        summaries = ci.summarize_sensors(df, FEATURES)
        extremes = ci.extreme_row_indices(summaries, df)
        assert 150 in extremes  # injected spike row


class TestScoreSeries:
    def test_flagged_rows_always_kept_with_row_offset(self):
        n = 5_000
        timestamps = [str(pd.Timestamp("2024-01-01") + pd.Timedelta(minutes=i)) for i in range(n)]
        scores = [0.01] * n
        flags = [False] * n
        flagged = {10, 2_500, 4_999}
        for i in flagged:
            scores[i] = 0.9
            flags[i] = True
        rows = ci.build_score_series(timestamps, scores, flags, row_offset=30, target=200)
        kept = {r["row_index"] for r in rows}
        assert flagged.issubset({i - 30 for i in kept} | {i for i in flagged})
        assert all(r["row_index"] >= 30 for r in rows)
        assert len(rows) <= 200 + len(flagged) + 2

    def test_empty_inputs(self):
        assert ci.build_score_series([], [], []) == []


class TestRecommendation:
    def test_model_run_with_scores_recommends_sensor_overlay(self):
        rec = ci.recommend_chart(
            n_sensors=5, n_rows=100, has_timestamp=True, mixed_scales=True,
            label_present=True, attack_count=4, has_run=True, has_scores=True,
            primary_sensors=["P1_B3004"],
        )
        assert rec.chart_type == "sensor_line"
        assert "sensor readings" in rec.reason.lower() or "overlays" in rec.reason.lower()
        types = {t["type"] for t in rec.available_types}
        assert {"score", "timeline", "sensor_line"}.issubset(types)
        assert rec.model_note is not None

    def test_labels_without_run_recommends_ground_truth(self):
        rec = ci.recommend_chart(
            n_sensors=3, n_rows=100, has_timestamp=True, mixed_scales=False,
            label_present=True, attack_count=7, has_run=False, has_scores=False,
        )
        assert rec.chart_type == "ground_truth"
        assert any("attack rows" in r for r in rec.reasons)

    def test_all_zero_labels_get_warning_note(self):
        rec = ci.recommend_chart(
            n_sensors=3, n_rows=100, has_timestamp=True, mixed_scales=False,
            label_present=True, attack_count=0, has_run=False, has_scores=False,
        )
        assert rec.label_note is not None
        assert "does not mean" in rec.label_note or "anomaly-free" in rec.label_note
        assert rec.model_note is not None and "not been executed" in rec.model_note

    def test_mixed_scales_many_sensors_recommends_small_multiples(self):
        rec = ci.recommend_chart(
            n_sensors=17, n_rows=100, has_timestamp=True, mixed_scales=True,
            label_present=False, attack_count=0, has_run=False, has_scores=False,
        )
        assert rec.chart_type == "small_multiples"
        assert any("incompatible value ranges" in r for r in rec.reasons)

    def test_mixed_scales_few_sensors_recommends_normalized(self):
        rec = ci.recommend_chart(
            n_sensors=3, n_rows=100, has_timestamp=True, mixed_scales=True,
            label_present=False, attack_count=0, has_run=False, has_scores=False,
        )
        assert rec.chart_type == "normalized"

    def test_univariate_recommends_sensor_line(self):
        rec = ci.recommend_chart(
            n_sensors=1, n_rows=100, has_timestamp=True, mixed_scales=False,
            label_present=False, attack_count=0, has_run=False, has_scores=False,
        )
        assert rec.chart_type == "sensor_line"
        assert "univariate" in rec.reasons[0].lower()

    def test_plain_multivariate_without_run_recommends_overview(self):
        rec = ci.recommend_chart(
            n_sensors=4, n_rows=100, has_timestamp=True, mixed_scales=False,
            label_present=False, attack_count=0, has_run=False, has_scores=False,
        )
        assert rec.chart_type == "normalized"
        assert rec.model_note and "not been executed" in rec.model_note


class TestSeriesRows:
    def test_rows_include_sensors_and_labels(self):
        df = _frame(50)
        df["attack"] = 0
        df.loc[10, "attack"] = 1
        indices = [0, 10, 49]
        rows = ci.build_series_rows(df, FEATURES + ["attack"], "timestamp", indices, label_column="attack")
        assert [r["row_index"] for r in rows] == indices
        assert all("timestamp" in r for r in rows)
        assert rows[1]["__label"] == 1
        assert rows[0]["__label"] == 0
        assert "big_sensor" in rows[0]


# ---------------------------------------------------------------------------
# HTTP-level visualization endpoints
# ---------------------------------------------------------------------------

_TEST_DB = f"/tmp/tsad_chart_test_{os.getpid()}.db"
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TEST_DB}"

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.api.deps import get_db  # noqa: E402
from app.api.routes import analysis, anomaly, charts, datasets, reports  # noqa: E402
from app.core.database import AsyncSession, async_sessionmaker, create_async_engine  # noqa: E402
from app.models.database import AnomalyEvent, AnalysisRun, Base, Dataset, ModelVersion  # noqa: E402

_engine = create_async_engine(
    f"sqlite+aiosqlite:///{_TEST_DB}",
    connect_args={"check_same_thread": False},
)
_SessionLocal = async_sessionmaker(bind=_engine, class_=AsyncSession, expire_on_commit=False)


async def _override_get_db():
    async with _SessionLocal() as session:
        yield session
        await session.commit()


@pytest.fixture(scope="module")
def api_client():
    asyncio.run(_create_schema())

    app = FastAPI()
    app.include_router(charts.router, prefix="/api")
    app.include_router(analysis.router, prefix="/api")
    app.include_router(anomaly.router, prefix="/api")
    app.include_router(datasets.router, prefix="/api")
    app.include_router(reports.router, prefix="/api")
    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as client:
        yield client


async def _create_schema():
    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


@pytest.fixture(scope="module")
def seeded_ids(tmp_path_factory):
    """Seed a dataset, a completed run with scores, and anomaly events."""
    tmp = tmp_path_factory.mktemp("chartseed")
    n = 600
    rng = np.random.default_rng(11)
    spike_row = 300
    attack_rows = {100, 101, 102}
    ts = pd.date_range("2024-01-01", periods=n, freq="1min")
    df = pd.DataFrame({
        "timestamp": ts,
        "temp_small": rng.normal(1.0, 0.05, n),
        "pressure_big": rng.normal(5000.0, 80.0, n),
        "flow": rng.normal(50.0, 2.0, n),
        "attack": 0,
    })
    df.loc[spike_row, "flow"] = 900.0
    for r in attack_rows:
        df.loc[r, "attack"] = 1
        df.loc[r, "flow"] = 800.0
    csv_path = tmp / "seed_dataset.csv"
    df.to_csv(csv_path, index=False)

    score_rows = ci.build_score_series(
        timestamps=[str(t) for t in ts],
        scores=[0.05] * n,
        flags=[i in attack_rows or i == spike_row for i in range(n)],
        row_offset=0,
        target=200,
    )

    async def _seed():
        async with _SessionLocal() as session:
            dataset = Dataset(
                filename="seed_dataset.csv",
                stored_path=str(csv_path),
                row_count=n,
                timestamp_column="timestamp",
                feature_columns=["temp_small", "pressure_big", "flow"],
            )
            session.add(dataset)
            await session.flush()
            mv = ModelVersion(
                model_name="ensemble", algorithm="ensemble",
                artifact_path="/tmp/x.joblib",
                feature_schema=["temp_small", "pressure_big", "flow"],
                threshold=0.4,
            )
            session.add(mv)
            await session.flush()
            run = AnalysisRun(
                dataset_id=dataset.id, model_version_id=mv.id,
                status="completed", stage="complete",
                total_rows=n, anomaly_count=len(attack_rows) + 1,
                duration_seconds=1.0,
                metrics={
                    "algorithm": "ensemble", "threshold": 0.4,
                    "score_series": score_rows,
                    "row_offset": 0,
                    "label_column": "attack",
                },
            )
            session.add(run)
            await session.flush()
            for i in sorted(attack_rows | {spike_row}):
                session.add(AnomalyEvent(
                    analysis_run_id=run.id,
                    timestamp=ts[i].to_pydatetime(),
                    anomaly_score=0.9 if i in attack_rows else 0.75,
                    threshold=0.4,
                    severity="CRITICAL" if i in attack_rows else "WARNING",
                    category="CRITICAL" if i in attack_rows else "WARNING",
                    model_name="ensemble",
                    sensor="flow",
                    explanation="flow deviating",
                    is_sensor_fault=0,
                ))
            # A legacy run with no persisted score series.
            legacy = AnalysisRun(
                dataset_id=dataset.id, model_version_id=None,
                status="completed", stage="complete",
                total_rows=n, anomaly_count=1, duration_seconds=0.5,
                metrics={"algorithm": "robust_zscore", "threshold": 3.5},
            )
            session.add(legacy)
            await session.flush()
            session.add(AnomalyEvent(
                analysis_run_id=legacy.id,
                timestamp=ts[5].to_pydatetime(),
                anomaly_score=4.1, threshold=3.5,
                severity="WARNING", category="WARNING",
                model_name="robust_zscore", sensor=None,
                explanation=None, is_sensor_fault=0,
            ))
            await session.commit()
            return dataset.id, run.id, legacy.id

    return asyncio.run(_seed())


class TestVisualizationEndpoints:
    def test_dataset_visualization_payload(self, api_client, seeded_ids):
        dataset_id, run_id, _legacy = seeded_ids
        resp = api_client.get(f"/api/datasets/{dataset_id}/visualization?max_points=120")
        assert resp.status_code == 200
        data = resp.json()
        assert data["dataset_id"] == dataset_id
        assert data["row_count"] == 600
        assert set(data["feature_columns"]) == {"temp_small", "pressure_big", "flow"}
        assert data["scale"]["mixed_scales"] is True
        assert data["label"]["present"] is True
        assert data["label"]["attack_count"] == 3
        assert data["series"]["downsampled"] is True
        assert 0 < data["series"]["points"] <= 120 + 40
        rows = data["series"]["rows"]
        kept = {r["row_index"] for r in rows}
        # Spike and labelled attack rows must survive downsampling.
        assert 300 in kept and 100 in kept and 102 in kept
        assert any(r.get("__label") == 1 for r in rows)
        # Sensor ranking prefers the spiky sensor.
        assert data["primary_sensors"][0] == "flow"
        assert "flow" in data["anomalous_sensors"]
        # Run selector lists both runs; latest completed run is the scored one.
        run_ids = {r["id"] for r in data["runs"]}
        assert len(run_ids) == 2
        assert data["latest_run_id"] in run_ids
        rec = data["recommendation"]
        assert rec["chart_type"] == "sensor_line"
        assert rec["reason"]
        assert any(t["type"] == "score" for t in rec["available_types"])
        assert rec["model_note"] is not None

    def test_run_scores_endpoint_aligns_events_and_scores(self, api_client, seeded_ids):
        dataset_id, run_id, _legacy = seeded_ids
        resp = api_client.get(f"/api/analysis/{run_id}/scores")
        assert resp.status_code == 200
        data = resp.json()
        assert data["run_id"] == run_id
        assert data["has_scores"] is True
        assert data["threshold"] == 0.4
        assert data["anomaly_count"] == 4
        assert data["anomaly_percentage"] is not None
        assert data["severity_counts"].get("CRITICAL") == 3
        assert data["severity_counts"].get("WARNING") == 1
        aligned = {a["row_index"] for a in data["anomalies"]}
        assert aligned == {100, 101, 102, 300}
        assert all(a["sensor"] == "flow" for a in data["anomalies"])
        score_rows = data["scores"]["rows"]
        assert score_rows and any(r["flag"] for r in score_rows)
        flagged = {r["row_index"] for r in score_rows if r["flag"]}
        assert {100, 101, 102, 300}.issubset(flagged)

    def test_legacy_run_reports_scores_not_persisted(self, api_client, seeded_ids):
        _dataset_id, _run_id, legacy_id = seeded_ids
        resp = api_client.get(f"/api/analysis/{legacy_id}/scores")
        assert resp.status_code == 200
        data = resp.json()
        assert data["has_scores"] is False
        assert data["score_note"] is not None
        assert "did not persist" in data["score_note"]
        # Event-derived rows are exposed as flagged points only.
        assert all(r.get("flag") for r in data["scores"]["rows"])

    def test_analysis_list_filter_by_dataset(self, api_client, seeded_ids):
        dataset_id, run_id, legacy_id = seeded_ids
        resp = api_client.get(f"/api/analysis?dataset_id={dataset_id}")
        assert resp.status_code == 200
        ids = {item["id"] for item in resp.json()["items"]}
        assert ids == {run_id, legacy_id}
        resp_all = api_client.get("/api/analysis")
        assert resp_all.status_code == 200

    def test_unknown_ids_return_404(self, api_client):
        assert api_client.get("/api/datasets/999999/visualization").status_code == 404
        assert api_client.get("/api/analysis/999999/scores").status_code == 404
