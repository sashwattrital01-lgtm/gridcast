"""Out-of-time model comparison and calibration scorecard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from gridcast.dashboard.client import DashboardAPIError, api_base_url, get_metrics
from gridcast.dashboard.presentation import horizon_comparison, model_comparison

st.title("Model scorecard", anchor=False)
st.markdown(
    "How much error remains at each lead time? The 2024 test follows training and calibration."
)

try:
    metrics = get_metrics(api_base_url())
except DashboardAPIError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()

selected = metrics["selected_model"]
selected_metrics = metrics["test_metrics"][selected]
naive = metrics["test_metrics"]["seasonal_naive_24h"]
improvement = metrics["comparison_summary_test"]["selected_vs_seasonal_naive_24h_improvement_pct"]
coverage = metrics["test_coverage"]

with st.container(horizontal=True):
    st.metric(
        "Held-out test MAE",
        f"{selected_metrics['mae_mw']:,.0f} MW",
        f"{improvement:.1f}% lower than 24-hour baseline",
        delta_color="inverse",
        delta_arrow="down",
        border=True,
    )
    st.metric(
        "Held-out test RMSE",
        f"{selected_metrics['rmse_mw']:,.0f} MW",
        f"24-hour baseline {naive['rmse_mw']:,.0f} MW",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    st.metric(
        "Evaluated test points",
        f"{coverage['evaluated_test_predictions']:,}",
        f"{coverage['coverage_pct']:.2f}% of expected hourly pairs",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )
    st.metric(
        "Peak-load MAE",
        f"{selected_metrics['peak_metrics']['peak_load_mae_mw']:,.0f} MW",
        f"{selected_metrics['peak_metrics']['complete_windows']} complete daily windows",
        delta_color="off",
        delta_arrow="off",
        border=True,
    )

with st.card(
    "2024 error by forecast horizon",
    icon=":material/trending_up:",
    caption="Every point is an out-of-time rolling-origin prediction; lower error is better.",
):
    horizon_data = horizon_comparison(metrics)
    st.echarts_chart(
        {
            "animation": False,
            "legend": {"data": ["GridCast model", "24-hour seasonal naive"]},
            "tooltip": {"trigger": "axis", "valueFormatter": "%,d MW"},
            "dataset": {"source": horizon_data},
            "xAxis": {"type": "category", "name": "Horizon"},
            "yAxis": {"type": "value", "name": "MAE (MW)"},
            "dataZoom": [{"type": "inside"}, {"type": "slider"}],
            "series": [
                {
                    "type": "line",
                    "name": "GridCast model",
                    "showSymbol": False,
                    "encode": {"x": "Forecast horizon", "y": "Selected model MAE"},
                },
                {
                    "type": "line",
                    "name": "24-hour seasonal naive",
                    "showSymbol": False,
                    "lineStyle": {"type": "dashed"},
                    "encode": {"x": "Forecast horizon", "y": "24-hour baseline MAE"},
                },
            ],
        },
        height=360,
        alt=(
            "2024 test mean absolute error by forecast horizon, comparing GridCast "
            "with the 24-hour seasonal-naive baseline"
        ),
    )

selected_metric = st.segmented_control(
    "Error measure",
    ["MAE", "RMSE", "MAPE", "MASE"],
    default="MAE",
    selection_mode="single",
    key="scorecard_metric",
)
comparison = model_comparison(metrics)
if selected_metric == "RMSE":
    comparison = comparison.drop(
        columns=[
            "MAE (MW)",
            "MAPE",
            "MASE (24 h)",
            "Peak-load MAE (MW)",
            "Peak-hour timing error (h)",
        ]
    )
elif selected_metric == "MAPE":
    comparison = comparison.drop(
        columns=[
            "MAE (MW)",
            "RMSE (MW)",
            "MASE (24 h)",
            "Peak-load MAE (MW)",
            "Peak-hour timing error (h)",
        ]
    )
elif selected_metric == "MASE":
    comparison = comparison.drop(
        columns=[
            "MAE (MW)",
            "RMSE (MW)",
            "MAPE",
            "Peak-load MAE (MW)",
            "Peak-hour timing error (h)",
        ]
    )
else:
    comparison = comparison.drop(
        columns=["RMSE (MW)", "MAPE", "MASE (24 h)", "Peak-hour timing error (h)"]
    )
st.dataframe(
    comparison,
    hide_index=True,
    column_config={
        "MAE (MW)": st.column_config.NumberColumn(format="%,.0f"),
        "RMSE (MW)": st.column_config.NumberColumn(format="%,.0f"),
        "MAPE": st.column_config.NumberColumn(format="percent"),
        "MASE (24 h)": st.column_config.NumberColumn(format="%.3f"),
        "Peak-load MAE (MW)": st.column_config.NumberColumn(format="%,.0f"),
        "Peak-hour timing error (h)": st.column_config.NumberColumn(format="%.1f"),
    },
    alt=(
        "Held-out 2024 error comparison across the training-mean, seasonal-naive, "
        "and fitted candidate models"
    ),
)

st.subheader("Uncertainty calibration")
interval_80 = selected_metrics["interval_80"]["empirical_coverage"]
interval_90 = selected_metrics["interval_90"]["empirical_coverage"]
nominal_vs_observed = pd.DataFrame(
    [
        {"Interval": "Nominal 80%", "Coverage": 0.8, "Observed 2024 test": interval_80},
        {"Interval": "Nominal 90%", "Coverage": 0.9, "Observed 2024 test": interval_90},
    ]
)
st.echarts_chart(
    {
        "legend": {},
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "dataset": {"source": nominal_vs_observed},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
        "series": [
            {"type": "bar", "name": "Nominal", "encode": {"x": "Interval", "y": "Coverage"}},
            {
                "type": "bar",
                "name": "Observed 2024 test",
                "encode": {"x": "Interval", "y": "Observed 2024 test"},
            },
        ],
    },
    height=260,
    alt="Observed 2024 test coverage is below nominal for both empirical residual intervals",
)
st.warning(
    f"Intervals calibrated on 2023 reached {interval_80:.1%} / {interval_90:.1%} "
    "coverage on the 2024 test, below their nominal 80% / 90% levels. Treat these as "
    "empirical ranges with calibration drift, not guarantees.",
    icon=":material/warning:",
)

with st.expander("Evaluation design"):
    st.markdown(
        f"- **Selected model:** `{selected}` — {metrics['selection_criterion']}.\n"
        f"- **Target:** {metrics['target_formulation']}.\n"
        f"- **Test window:** {metrics['splits']['test']['start_utc']} to "
        f"{metrics['splits']['test']['end_utc']}.\n"
        f"- **Rolling origins:** {coverage['distinct_rolling_origins']:,}; "
        f"{coverage['horizon_hours']}-hour horizon; {coverage['excluded_test_pairs']} "
        "origin-target pairs excluded for invalid source windows.\n"
        f"- **MASE scale:** {metrics['denominators']['mase_scale_24_mw']:,.2f} MW, "
        "computed from valid training pairs only."
    )
