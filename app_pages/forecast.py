"""Interactive, API-backed load forecast workspace."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from gridcast.dashboard.client import (
    DashboardAPIError,
    api_base_url,
    get_catalog,
    get_run_csv,
    run_forecast,
)
from gridcast.dashboard.presentation import forecast_chart_frame, forecast_table
from gridcast.dashboard.report import build_forecast_pdf

base_url = api_base_url()
st.title("PJM load outlook", anchor=False)
try:
    catalog = get_catalog(base_url)
except DashboardAPIError as exc:
    st.error(str(exc), icon=":material/error:")
    st.button("Retry catalog")
    st.stop()

min_origin = datetime.fromisoformat(catalog["min_forecast_origin_utc"].replace("Z", "+00:00"))
max_origin = datetime.fromisoformat(catalog["max_forecast_origin_utc"].replace("Z", "+00:00"))
default_origin = datetime.fromisoformat(catalog["default_origin_utc"].replace("Z", "+00:00"))

with st.sidebar:
    st.subheader("Forecast settings", anchor=False)
    origin_date = st.date_input(
        "Last observation · UTC",
        value=default_origin.date(),
        min_value=min_origin.date(),
        max_value=max_origin.date(),
        key="forecast_origin_date",
    )
    min_hour = min_origin.hour if origin_date == min_origin.date() else 0
    max_hour = max_origin.hour if origin_date == max_origin.date() else 23
    available_hours = list(range(min_hour, max_hour + 1))
    default_hour = default_origin.hour if origin_date == default_origin.date() else max_hour
    origin_hour = st.selectbox(
        "Observation hour",
        options=available_hours,
        index=available_hours.index(default_hour),
        format_func=lambda hour: f"{hour:02d}:00 UTC",
        key="forecast_origin_hour",
    )
    horizon = st.slider(
        "Forecast horizon",
        catalog["min_horizon_hours"],
        catalog["max_horizon_hours"],
        catalog["default_horizon_hours"],
        format="%d h",
        key="horizon",
    )
    history_hours = st.select_slider(
        "Previous hours shown",
        options=[24, 48, 72, 168, 240, 336],
        value=48,
        format_func=lambda hours: f"{hours} h",
        key="history",
    )
    st.divider()
    st.subheader("Demand scenario", anchor=False)
    shock_pct = st.slider(
        "Load shift",
        -30.0,
        30.0,
        0.0,
        step=2.5,
        format="%.1f%%",
        key="shift",
        help="Scale the forecast for a what-if comparison without refitting the model.",
    )
    threshold_mw = None
    if st.toggle("Compare with a threshold", key="threshold_enabled"):
        threshold_mw = st.slider(
            "Threshold (MW)",
            50_000,
            200_000,
            100_000,
            step=1_000,
            key="threshold",
        )
    st.caption("The outlook updates when you change a setting.")

payload = {
    "region": catalog["region"],
    "origin": f"{origin_date.isoformat()}T{origin_hour:02d}:00:00Z",
    "horizon_hours": horizon,
    "history_hours": history_hours,
    "peak_threshold_mw": threshold_mw,
    "shock_pct": shock_pct,
}
try:
    with st.skeleton(height=125):
        result = run_forecast(base_url, payload)
except DashboardAPIError as exc:
    st.error(str(exc), icon=":material/error:")
    st.button("Retry forecast")
    st.stop()

if result["status"] == "insufficient_valid_observations":
    st.warning(
        result.get("empty_reason") or "This origin has insufficient valid observations.",
        icon=":material/warning:",
    )
    st.stop()
if result["status"] == "partial":
    st.warning(
        f"{len(result['excluded_steps'])} requested forecast step(s) were excluded because "
        "required source observations were invalid or missing. No values were interpolated.",
        icon=":material/warning:",
    )

inputs = result["normalized_inputs"]
actual_count = sum(p["actual_demand_mw"] is not None for p in result["forecast"])
period = "Historical replay" if actual_count else "No actuals available"
when = datetime.fromisoformat(inputs["origin_utc"]).strftime("%d %b %Y · %H:%M UTC")
st.caption(f"{period}   /   {when}   /   Next {inputs['horizon_hours']} hours")
if origin_date.year < 2024:
    st.info(
        "This origin overlaps model fitting or calibration. Use the scorecard for held-out results."
    )
if horizon > 24:
    st.info("The scorecard evaluates hours 1–24. Later hours extend beyond that test.")

peak = result["peak_summary"]
peak_point = max(result["forecast"], key=lambda point: point["forecast_mw"])
baseline_delta = peak_point["forecast_mw"] - peak_point["seasonal_naive_24h_mw"]
with st.grid(min_column_width=210):
    st.metric(
        "Forecast peak",
        f"{peak['peak_forecast_mw']:,.0f} MW",
        datetime.fromisoformat(peak_point["target_utc"]).strftime("%d %b · %H:%M UTC"),
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    st.metric(
        "Prior day at peak hour",
        f"{peak_point['seasonal_naive_24h_mw']:,.0f} MW",
        f"{baseline_delta:+,.0f} MW forecast gap",
        delta_color="off",
        border=True,
        help="The seasonal benchmark repeats the last 24 observed hours.",
    )
    st.metric(
        "Scenario peak",
        f"{peak['peak_scenario_mw']:,.0f} MW",
        f"{inputs['shock_pct']:+.1f}% load shift",
        delta_color="off",
        border=True,
    )
    if peak.get("peak_threshold_mw") is None:
        st.metric(
            "80% range at peak",
            f"{peak_point['upper_80_mw'] - peak_point['lower_80_mw']:,.0f} MW",
            "Width of the inner band",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )
    else:
        st.metric(
            "Hours at or above threshold",
            f"{peak['threshold_exceedance_hours']} / {len(result['forecast'])}",
            f"Base case {peak['baseline_threshold_exceedance_hours']} hours",
            delta_color="off",
            delta_arrow="off",
            border=True,
        )

with st.card(
    "Hourly demand · MW",
    icon=":material/show_chart:",
    caption="Drag the time window to zoom. Shading shows uncertainty in the base forecast.",
):
    chart_data = forecast_chart_frame(result)
    if chart_data.empty:
        st.warning("No forecast points are available for this run.")
    else:
        data = chart_data.copy()
        data["utc"] = data["utc"].map(lambda value: value.isoformat())
        data["80% width"] = data["80% high"] - data["80% low"]
        data["90% width"] = data["90% high"] - data["90% low"]
        line = {"type": "line", "showSymbol": len(result["forecast"]) == 1, "symbolSize": 6}
        band = {
            "type": "line",
            "stackStrategy": "all",
            "silent": True,
            "showSymbol": False,
            "color": "#4382ef",
            "tooltip": {"show": False},
            "lineStyle": {"width": 0},
        }
        series: list[dict[str, Any]] = [
            {
                **line,
                "name": "Observed load",
                "color": "#059889",
                "encode": {"x": "utc", "y": "Observed load"},
            },
            {
                **band,
                "name": "90% range",
                "stack": "outer",
                "encode": {"x": "utc", "y": "90% low"},
            },
            {
                **band,
                "name": "90% range",
                "stack": "outer",
                "encode": {"x": "utc", "y": "90% width"},
                "areaStyle": {"opacity": 0.1},
            },
            {
                **band,
                "name": "80% range",
                "stack": "inner",
                "encode": {"x": "utc", "y": "80% low"},
            },
            {
                **band,
                "name": "80% range",
                "stack": "inner",
                "encode": {"x": "utc", "y": "80% width"},
                "areaStyle": {"opacity": 0.2},
            },
            {
                **line,
                "name": "GridCast forecast",
                "color": "#3774ed",
                "encode": {"x": "utc", "y": "Model forecast"},
                "lineStyle": {"width": 2.5},
                "markLine": {
                    "silent": True,
                    "symbol": "none",
                    "data": [
                        {
                            "xAxis": result["normalized_inputs"]["origin_utc"],
                            "label": {"formatter": "Origin"},
                        }
                    ],
                },
            },
            {
                **line,
                "name": "24-hour baseline",
                "color": "#b98545",
                "encode": {"x": "utc", "y": "24-hour baseline"},
                "lineStyle": {"type": "dashed"},
            },
        ]
        if threshold_mw is not None:
            series[-2]["markLine"]["data"].append(
                {
                    "yAxis": threshold_mw,
                    "label": {"formatter": "Threshold", "position": "insideStartTop"},
                    "lineStyle": {"color": "#de7355"},
                }
            )
        if result["normalized_inputs"]["shock_pct"] != 0:
            series.append(
                {
                    **line,
                    "name": "Scenario forecast",
                    "color": "#b557dd",
                    "encode": {"x": "utc", "y": "Scenario forecast"},
                    "lineStyle": {"type": "dotted"},
                }
            )
        st.echarts_chart(
            {
                "useUTC": True,
                "animation": False,
                "grid": {"top": 64, "left": 12, "right": 22, "bottom": 58, "containLabel": True},
                "legend": {
                    "type": "scroll",
                    "data": [s["name"] for s in series if "stack" not in s],
                },
                "tooltip": {"trigger": "axis", "valueFormatter": "%,d MW"},
                "dataset": {"source": data},
                "xAxis": {"type": "time", "axisLabel": {"hideOverlap": True}},
                "yAxis": {"type": "value", "scale": True, "splitNumber": 5},
                "dataZoom": [{"type": "inside"}, {"type": "slider"}],
                "series": series,
            },
            height=360,
            alt=(
                "PJM hourly observations followed by the GridCast forecast, "
                "baseline, and empirical uncertainty ranges"
            ),
        )

    st.caption(
        "The inner and outer bands target 80% and 90% coverage. Both fell short in the 2024 test. "
        "Open Model scorecard for measured coverage."
    )

st.subheader("Hourly breakdown", anchor=False)
table = forecast_table(result)
st.dataframe(
    table,
    hide_index=True,
    column_config={
        "Forecast (MW)": st.column_config.NumberColumn(format="%,.0f"),
        "24-hour baseline (MW)": st.column_config.NumberColumn(format="%,.0f"),
        "Scenario (MW)": st.column_config.NumberColumn(format="%,.0f"),
        "Observed (MW)": st.column_config.NumberColumn(format="%,.0f"),
    },
    alt="Timestamped forecast values, empirical ranges, baseline, scenario, and archived actuals",
)

try:
    csv_data = get_run_csv(base_url, result["run_id"])
except DashboardAPIError as exc:
    st.error(str(exc), icon=":material/error:")
else:
    pdf_data = build_forecast_pdf(result, catalog["source"]["acknowledgment"])
    with st.container(horizontal=True):
        st.download_button(
            "Download run CSV",
            data=csv_data,
            file_name=f"gridcast-{result['run_id']}.csv",
            mime="text/csv",
            icon=":material/download:",
            type="primary",
            on_click="ignore",
        )
        st.download_button(
            "Download PDF brief",
            data=pdf_data,
            file_name=f"gridcast-{result['run_id']}.pdf",
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            on_click="ignore",
        )
    st.caption(
        f"Run `{result['run_id']}` · model `{result['model_version']}` · "
        f"source index SHA-256 `{result['source_index_sha256'][:16]}…`"
    )
