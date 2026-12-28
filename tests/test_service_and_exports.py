"""FastAPI service contract, reconciliation, failure-mode, and CSV export tests."""

from __future__ import annotations

import csv
import io
import shutil
from pathlib import Path

import polars as pl
import pytest
from fastapi.testclient import TestClient

from gridcast.config import ARTIFACTS_DIR, BACKTEST_PREDICTIONS_PARQUET, MODEL_JOBLIB
from gridcast.service.app import create_app


@pytest.fixture(scope="module")
def client() -> TestClient:
    if not (ARTIFACTS_DIR / MODEL_JOBLIB).exists():
        pytest.skip("Built GridCast artifacts not present")
    return TestClient(create_app(ARTIFACTS_DIR))


def test_health_and_catalog_contract(client: TestClient) -> None:
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["ready"] is True
    assert body["freshness"] == "verified_local_cache"
    assert body["artifact_integrity"] == "verified"
    assert body["source_file_count"] == 12

    catalog = client.get("/api/v1/catalog")
    assert catalog.status_code == 200
    cat = catalog.json()
    assert cat["region"] == "PJM"
    assert cat["unit"] == "MW"
    assert cat["min_horizon_hours"] == 1
    assert cat["max_horizon_hours"] == 48
    assert cat["valid_observation_count"] == 52_457
    assert cat["excluded_observation_count"] == 151
    assert "EIA" in cat["source"]["acknowledgment"]


def test_metrics_reconcile_to_backtest_predictions(client: TestClient) -> None:
    resp = client.get("/api/v1/metrics")
    assert resp.status_code == 200
    metrics = resp.json()
    selected = metrics["selected_model"]
    reported = metrics["test_metrics"][selected]

    bt = pl.read_parquet(ARTIFACTS_DIR / BACKTEST_PREDICTIONS_PARQUET)
    assert bt.height == reported["n_predictions"]
    abs_err = (bt["pred_selected_mw"] - bt["actual_demand_mw"]).abs()
    mae = float(abs_err.mean())
    rmse = float(((abs_err**2).mean()) ** 0.5)
    assert reported["mae_mw"] == pytest.approx(mae, abs=0.05)
    assert reported["rmse_mw"] == pytest.approx(rmse, abs=0.05)

    cov90 = float(
        (
            (bt["actual_demand_mw"] >= bt["lower_90_mw"])
            & (bt["actual_demand_mw"] <= bt["upper_90_mw"])
        ).mean()
    )
    assert reported["interval_90"]["empirical_coverage"] == pytest.approx(cov90, abs=0.001)


def test_quality_endpoint_reports_source_exclusions_without_imputation(client: TestClient) -> None:
    response = client.get("/api/v1/quality")
    assert response.status_code == 200
    body = response.json()
    quality = body["quality_summary"]
    assert quality["domain_bound_excluded_count"] == 9
    assert quality["raw_missing_demand_count"] == 142
    assert quality["total_excluded_rows"] == 151
    excluded = quality["domain_excluded_rows"]
    assert len(excluded) == 9
    assert all("eia_demand_imputed_mw" not in row for row in excluded)
    assert len(body["source_files"]) == 12


def test_forecast_determinism_scenario_separation_and_csv_identity(client: TestClient) -> None:
    payload = {
        "region": "PJM",
        "origin": "2024-07-15T12:00:00Z",
        "horizon_hours": 24,
        "peak_threshold_mw": 140_000.0,
        "shock_pct": 5.0,
    }
    r1 = client.post("/api/v1/forecast", json=payload)
    r2 = client.post("/api/v1/forecast", json=payload)
    assert r1.status_code == 200 and r2.status_code == 200
    d1, d2 = r1.json(), r2.json()
    assert d1["run_id"] == d2["run_id"]
    assert d1["status"] == "ok"
    assert len(d1["forecast"]) == 24
    assert sum(1 for pt in d1["forecast"] if pt["is_peak_hour"]) == 1

    # Scenario shock stays distinct from base model forecast
    first = d1["forecast"][0]
    assert first["scenario_forecast_mw"] == pytest.approx(first["forecast_mw"] * 1.05, abs=0.05)
    assert (
        first["lower_90_mw"] <= first["lower_80_mw"] <= first["upper_80_mw"] <= first["upper_90_mw"]
    )

    # CSV export matches JSON response row-for-row under exact run_id
    csv_resp = client.get(d1["export_csv_url"])
    assert csv_resp.status_code == 200
    assert csv_resp.headers["x-gridcast-run-id"] == d1["run_id"]
    rows = list(csv.DictReader(io.StringIO(csv_resp.text)))
    assert len(rows) == len(d1["forecast"])
    for pt, row in zip(d1["forecast"], rows, strict=True):
        assert row["run_id"] == d1["run_id"]
        assert int(row["horizon_hours"]) == pt["horizon_hours"]
        assert row["target_utc"] == pt["target_utc"]
        assert float(row["forecast_mw"]) == pytest.approx(pt["forecast_mw"], abs=0.01)
        assert float(row["scenario_forecast_mw"]) == pytest.approx(
            pt["scenario_forecast_mw"], abs=0.01
        )
        assert float(row["lower_90_mw"]) == pytest.approx(pt["lower_90_mw"], abs=0.01)
        assert float(row["upper_90_mw"]) == pytest.approx(pt["upper_90_mw"], abs=0.01)

    # Unknown run_id returns 404
    assert client.get("/api/v1/exports/gc-doesnotexist0000.csv").status_code == 404


def test_forecast_valid_origin_on_excluded_sentinel_returns_explicit_empty(
    client: TestClient,
) -> None:
    resp = client.post(
        "/api/v1/forecast",
        json={"region": "PJM", "origin": "2021-10-19T04:00:00Z", "horizon_hours": 12},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "insufficient_valid_observations"
    assert body["forecast"] == []
    assert body["empty_reason"] is not None
    assert len(body["excluded_steps"]) == 12


def test_forecast_field_validation_rejects_bad_inputs(client: TestClient) -> None:
    assert (
        client.post(
            "/api/v1/forecast",
            json={"region": "ERCOT", "origin": "2024-07-15T12:00:00Z", "horizon_hours": 24},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/forecast",
            json={"region": "PJM", "origin": "2024-07-15T12:00:00Z", "horizon_hours": 0},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/forecast",
            json={"region": "PJM", "origin": "2024-07-15T12:00:00Z", "horizon_hours": 49},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/forecast",
            json={"region": "PJM", "origin": "2024-07-15T12:30:00Z", "horizon_hours": 24},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/forecast",
            json={"region": "PJM", "origin": "2010-01-01T00:00:00Z", "horizon_hours": 24},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/forecast",
            json={
                "region": "PJM",
                "origin": "2024-07-15T12:00:00Z",
                "horizon_hours": 24,
                "peak_threshold_mw": -100.0,
            },
        ).status_code
        == 422
    )


def test_missing_or_tampered_artifacts_return_503(tmp_path: Path) -> None:
    empty_client = TestClient(create_app(tmp_path / "missing_artifacts"))
    h = empty_client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.json()["status"] == "unavailable"
    assert h.json()["ready"] is False
    assert empty_client.get("/api/v1/catalog").status_code == 503
    assert empty_client.get("/api/v1/metrics").status_code == 503
    assert empty_client.get("/api/v1/quality").status_code == 503
    assert (
        empty_client.post(
            "/api/v1/forecast",
            json={"region": "PJM", "origin": "2024-07-15T12:00:00Z", "horizon_hours": 24},
        ).status_code
        == 503
    )

    if (ARTIFACTS_DIR / "metrics.json").exists():
        bad_dir = tmp_path / "tampered"
        shutil.copytree(ARTIFACTS_DIR, bad_dir)
        metrics_file = bad_dir / "metrics.json"
        metrics_file.write_text(metrics_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
        tampered_client = TestClient(create_app(bad_dir))
        th = tampered_client.get("/api/v1/health").json()
        assert th["status"] == "unavailable"
        assert th["artifact_integrity"] == "mismatch"
        assert tampered_client.get("/api/v1/metrics").status_code == 503
