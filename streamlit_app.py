"""GridCast Streamlit entry point."""

from __future__ import annotations

import streamlit as st

from gridcast.dashboard.client import DashboardAPIError, api_base_url, get_health

st.set_page_config(
    page_icon=":material/bolt:",
    layout="wide",
)

base_url = api_base_url()
page = st.navigation(
    [
        st.Page(
            "app_pages/forecast.py",
            title="Load desk",
            icon=":material/bolt:",
            help="Build a timestamped PJM load forecast, inspect its uncertainty, "
            "and download the exact run.",
        ),
        st.Page(
            "app_pages/scorecard.py",
            title="Model scorecard",
            icon=":material/query_stats:",
            help="Compare candidate models with chronological baselines on untouched "
            "2024 test observations.",
        ),
        st.Page(
            "app_pages/data_quality.py",
            title="Data & method",
            icon=":material/database:",
            help="Inspect EIA source vintages, quality exclusions, model boundaries, "
            "and reuse attribution.",
        ),
    ],
    position="top",
)

try:
    health = get_health(base_url)
except DashboardAPIError as exc:
    st.error(str(exc), icon=":material/error:")
    st.button("Retry connection")
    st.stop()

if not health.get("ready"):
    st.error(
        "Cannot load the verified model. " + ", ".join(health.get("issues", [])),
        icon=":material/error:",
    )
    st.button("Retry verification", on_click=get_health.clear)
    st.stop()

with st.sidebar:
    st.title("GridCast", icon=":material/bolt:", anchor=False)
    st.caption("PJM interconnection · Form EIA-930")

page.run()

with st.sidebar:
    st.divider()
    st.badge("Artifacts verified", icon=":material/verified:", color="green")
    st.caption(f"{health['source_file_count']} EIA files · Static archive")
    with st.expander("Service details"):
        st.code(health["model_version"], language=None, wrap_lines=True)
        st.caption("For historical analysis only. Unsuitable for dispatch decisions.")
