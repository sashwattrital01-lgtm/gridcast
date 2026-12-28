"""Pure transformations for dashboard charts and tables."""

from __future__ import annotations

from typing import Any

import pandas as pd


def forecast_chart_frame(result: dict[str, Any]) -> pd.DataFrame:
    """Combine the API's observed history and forecast into a chart-ready timeline."""
    rows: list[dict[str, Any]] = []
    for point in result["observed_history"]:
        rows.append(
            {
                "utc": point["utc_time_end_of_hour"],
                "Observed load": point["demand_mw"],
                "Model forecast": None,
                "80% low": None,
                "80% high": None,
                "90% low": None,
                "90% high": None,
                "24-hour baseline": None,
                "Scenario forecast": None,
            }
        )
    for point in result["forecast"]:
        rows.append(
            {
                "utc": point["target_utc"],
                "Observed load": point["actual_demand_mw"],
                "Model forecast": point["forecast_mw"],
                "80% low": point["lower_80_mw"],
                "80% high": point["upper_80_mw"],
                "90% low": point["lower_90_mw"],
                "90% high": point["upper_90_mw"],
                "24-hour baseline": point["seasonal_naive_24h_mw"],
                "Scenario forecast": point["scenario_forecast_mw"],
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["utc"] = pd.to_datetime(frame["utc"], utc=True)
    for column in frame.columns.drop("utc"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values("utc", kind="stable").reset_index(drop=True)


def forecast_table(result: dict[str, Any]) -> pd.DataFrame:
    """Return the exact timestamped forecast points in a readable table."""
    rows = [
        {
            "UTC target": point["target_utc"],
            "Forecast (MW)": point["forecast_mw"],
            "80% interval": f"{point['lower_80_mw']:,.0f}–{point['upper_80_mw']:,.0f}",
            "90% interval": f"{point['lower_90_mw']:,.0f}–{point['upper_90_mw']:,.0f}",
            "24-hour baseline (MW)": point["seasonal_naive_24h_mw"],
            "Scenario (MW)": point["scenario_forecast_mw"],
            "Observed (MW)": point["actual_demand_mw"],
            "Peak hour": "Peak" if point["is_peak_hour"] else "",
        }
        for point in result["forecast"]
    ]
    return pd.DataFrame(rows)


def model_comparison(metrics: dict[str, Any]) -> pd.DataFrame:
    """Create a model comparison from the API's held-out metrics."""
    rows = []
    for name, values in metrics["test_metrics"].items():
        peak = values.get("peak_metrics", {})
        rows.append(
            {
                "Model": name.replace("_", " "),
                "Predictions": values["n_predictions"],
                "MAE (MW)": values["mae_mw"],
                "RMSE (MW)": values["rmse_mw"],
                "MAPE": values["mape_pct"] / 100,
                "MASE (24 h)": values["mase_24"],
                "Peak-load MAE (MW)": peak.get("peak_load_mae_mw"),
                "Peak-hour timing error (h)": peak.get("peak_hour_timing_mae_hours"),
            }
        )
    return pd.DataFrame(rows)


def horizon_comparison(metrics: dict[str, Any]) -> pd.DataFrame:
    """Return out-of-time error by horizon, with the seasonal-naive benchmark."""
    return pd.DataFrame(
        [
            {
                "Forecast horizon": f"{row['horizon_hours']} h",
                "Selected model MAE": row["mae_mw"],
                "24-hour baseline MAE": row["seasonal_naive_24h_mae_mw"],
            }
            for row in metrics["test_horizon_breakdown"]
        ]
    )
