"""Focused tests for API-backed dashboard transformations and rendering."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from gridcast.dashboard import client as dashboard_client
from gridcast.dashboard.presentation import forecast_chart_frame, forecast_table
from gridcast.service.app import create_app

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def _forecast_result() -> dict:
    origin = datetime(2024, 12, 31, 23, tzinfo=UTC)
    history = [
        {
            "utc_time_end_of_hour": (origin - timedelta(hours=1)).isoformat(),
            "demand_mw": 91_000.0,
            "is_valid_observation": True,
            "exclusion_reason": None,
        },
        {
            "utc_time_end_of_hour": origin.isoformat(),
            "demand_mw": 92_000.0,
            "is_valid_observation": True,
            "exclusion_reason": None,
        },
    ]
    forecast = [
        {
            "horizon_hours": 1,
            "target_utc": (origin + timedelta(hours=1)).isoformat(),
            "forecast_mw": 93_000.0,
            "lower_80_mw": 89_000.0,
            "upper_80_mw": 97_000.0,
            "lower_90_mw": 87_000.0,
            "upper_90_mw": 99_000.0,
            "seasonal_naive_24h_mw": 90_000.0,
            "seasonal_naive_168h_mw": 88_000.0,
            "scenario_forecast_mw": 93_000.0,
            "exceeds_threshold": None,
            "baseline_exceeds_threshold": None,
            "is_peak_hour": True,
            "actual_demand_mw": None,
        }
    ]
    return {
        "run_id": "gc-test-run-0001",
        "status": "ok",
        "region": "PJM",
        "unit": "MW",
        "model_version": "gridcast-test",
        "selected_model": "xgboost_residual",
        "source_index_sha256": "0" * 64,
        "source_downloaded_at_utc": "2026-12-28T09:00:00Z",
        "freshness": "verified_local_cache",
        "normalized_inputs": {
            "region": "PJM",
            "origin_utc": origin.isoformat(),
            "horizon_hours": 1,
            "history_hours": 24,
            "peak_threshold_mw": None,
            "shock_pct": 0.0,
            "scenario_label": "Base model forecast; no scenario shock.",
        },
        "observed_history": history,
        "forecast": forecast,
        "excluded_steps": [],
        "peak_summary": {
            "peak_forecast_mw": 93_000.0,
            "peak_scenario_mw": 93_000.0,
            "peak_target_utc": forecast[0]["target_utc"],
            "peak_threshold_mw": None,
            "threshold_exceedance_hours": 0,
            "baseline_threshold_exceedance_hours": 0,
        },
        "export_csv_url": "/api/v1/exports/gc-test-run-0001.csv",
    }


def test_presentation_frames_keep_api_values_and_utc_order() -> None:
    result = _forecast_result()
    frame = forecast_chart_frame(result)
    table = forecast_table(result)

    assert frame["utc"].is_monotonic_increasing
    assert frame["Model forecast"].dropna().tolist() == [93_000.0]
    assert frame["Observed load"].dropna().tolist() == [91_000.0, 92_000.0]
    assert frame["90% low"].dropna().tolist() == [87_000.0]
    assert table.loc[0, "Forecast (MW)"] == 93_000.0
    assert table.loc[0, "Peak hour"] == "Peak"


def test_live_forecast_and_export_transform_reconcile() -> None:
    client = TestClient(create_app(ARTIFACTS))
    payload = {
        "region": "PJM",
        "origin": "2025-01-01T05:00:00Z",
        "horizon_hours": 24,
        "history_hours": 168,
        "peak_threshold_mw": 140_000,
        "shock_pct": 5,
    }
    response = client.post("/api/v1/forecast", json=payload)
    assert response.status_code == 200
    result = response.json()
    csv_response = client.get(result["export_csv_url"])
    assert csv_response.status_code == 200
    chart = forecast_chart_frame(result)
    table = forecast_table(result)
    assert len(table) == len(result["forecast"])
    assert chart["Model forecast"].dropna().tolist() == [
        point["forecast_mw"] for point in result["forecast"]
    ]
    assert result["run_id"] in csv_response.headers["content-disposition"]


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_load_desk_renders_api_backed_forecast_and_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _forecast_result()
    catalog = {
        "region": "PJM",
        "available_range": {
            "start_utc": "2019-01-01T06:00:00+00:00",
            "end_utc": "2025-01-01T05:00:00+00:00",
        },
        "min_forecast_origin_utc": "2019-01-08T06:00:00+00:00",
        "max_forecast_origin_utc": "2025-01-01T05:00:00+00:00",
        "default_origin_utc": "2025-01-01T05:00:00+00:00",
        "min_horizon_hours": 1,
        "max_horizon_hours": 48,
        "default_horizon_hours": 24,
        "source": {"acknowledgment": "U.S. Energy Information Administration (EIA), Form EIA-930."},
    }
    health = {
        "ready": True,
        "status": "ok",
        "model_version": "gridcast-test",
        "source_file_count": 12,
    }
    monkeypatch.setattr(dashboard_client, "get_health", lambda _url: health)
    monkeypatch.setattr(dashboard_client, "get_catalog", lambda _url: catalog)
    monkeypatch.setattr(dashboard_client, "run_forecast", lambda _url, _payload: result)
    monkeypatch.setattr(
        dashboard_client, "get_run_csv", lambda _url, _run_id: b"run_id,forecast_mw\n"
    )

    with patch.object(dashboard_client.st, "cache_resource"):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
        assert not app.exception
        assert app.download_button
        app.slider(key="horizon").set_value(12).run()

    assert not app.exception
    assert app.echarts_chart
    assert app.dataframe
    assert len(app.download_button) == 2

    def unavailable(_url: str, _payload: dict) -> dict:
        raise dashboard_client.DashboardAPIError("Forecast service unavailable")

    monkeypatch.setattr(dashboard_client, "run_forecast", unavailable)
    app.slider(key="shift").set_value(5.0).run()
    assert app.error and not app.exception
    assert not app.download_button and not app.metric


def test_dashboard_report_tracks_a_real_scenario() -> None:
    from gridcast.dashboard.report import build_forecast_pdf

    client = TestClient(create_app(ARTIFACTS))
    response = client.post(
        "/api/v1/forecast",
        json={
            "region": "PJM",
            "origin": "2024-12-30T23:00:00Z",
            "horizon_hours": 36,
            "shock_pct": 10,
            "peak_threshold_mw": 100000,
        },
    )
    result = response.json()
    table = forecast_table(result)
    assert (table["Scenario (MW)"] >= 100000).sum() == result["peak_summary"][
        "threshold_exceedance_hours"
    ]
    pdf = build_forecast_pdf(result, "EIA-930")
    assert pdf.startswith(b"%PDF-")
    assert result["run_id"].encode() in pdf
