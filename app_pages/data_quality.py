"""EIA source provenance, quality rules, and model methodology."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from gridcast.dashboard.client import DashboardAPIError, api_base_url, get_catalog, get_quality

st.title("Data & method", anchor=False)
st.markdown(
    "An auditable view of the source vintage and the exclusions used by the fitted "
    "forecasting pipeline. Source observations are not repaired or interpolated."
)

try:
    catalog = get_catalog(api_base_url())
    quality_data = get_quality(api_base_url())
except DashboardAPIError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()

quality = quality_data["quality_summary"]
with st.container(horizontal=True):
    st.metric(
        "PJM hourly rows", f"{quality['total_rows']:,}", "2019–2024 source window", border=True
    )
    st.metric(
        "Valid load observations",
        f"{quality['valid_rows']:,}",
        "MW targets used by analytics",
        delta_arrow="off",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Excluded source rows",
        f"{quality['total_excluded_rows']:,}",
        f"{quality['raw_missing_demand_count']} missing · "
        f"{quality['domain_bound_excluded_count']} invalid range",
        delta_arrow="off",
        delta_color="off",
        border=True,
    )
    st.metric(
        "UTC cadence",
        "Hourly" if quality["missing_utc_interval_count"] == 0 else "Gaps found",
        f"{quality['duplicate_utc_count']} duplicates · "
        f"{quality['missing_utc_interval_count']} gaps",
        delta_arrow="off",
        delta_color="off",
        border=True,
    )

with st.card(
    "Source and reuse",
    icon=":material/public:",
    caption="Official EIA Form 930 six-month BALANCE CSVs, filtered to the PJM balancing authority",
):
    st.markdown(catalog["source"]["acknowledgment"])
    st.caption(
        f"Source index SHA-256: `{catalog['source']['index_sha256']}` · "
        f"retrieved {catalog['source']['downloaded_at_utc']} · "
        f"{catalog['source']['file_count']} versioned source files"
    )
    st.warning(catalog["source"]["reuse_caveat"], icon=":material/gavel:")
    with st.container(horizontal=True):
        st.link_button(
            "EIA Grid Monitor documentation",
            catalog["source"]["docs_url"],
            icon=":material/open_in_new:",
        )
        st.link_button(
            "EIA reuse policy",
            catalog["source"]["reuse_policy_url"],
            icon=":material/open_in_new:",
        )
        st.link_button(
            "Source file index",
            catalog["source"]["index_url"],
            icon=":material/open_in_new:",
        )

with st.card(
    "Data-quality rules",
    icon=":material/rule:",
    caption=(
        "UTC is the sequence clock; source-local clock fields are preserved for "
        "daylight-saving diagnostics."
    ),
):
    bounds = quality_data["domain_bounds_mw"]
    st.markdown(
        f"- Load must be **positive** and at most "
        f"**{bounds['max_demand_inclusive_mw']:,.0f} MW**.\n"
        f"- `{quality['raw_missing_demand_count']}` blank source targets and "
        f"`{quality['domain_bound_excluded_count']}` out-of-domain "
        "observations remain missing in the model series; affected windows are "
        "explicitly excluded.\n"
        f"- The archive contains **{quality['repeated_local_time_count']}** repeated "
        "local-time fall-back records and "
        f"**{quality['hour_number_25_count']}** hour-25 markers; distinct UTC "
        "timestamps retain their ordering.\n"
        f"- Valid load range: **{quality['valid_demand_min_mw']:,.0f}–"
        f"{quality['valid_demand_max_mw']:,.0f} MW**."
    )
    if quality.get("domain_excluded_rows"):
        excluded_rows = pd.DataFrame(quality["domain_excluded_rows"])
        visible_columns = [
            column
            for column in (
                "utc_time_end_of_hour",
                "source_file",
                "demand_raw_mw",
                "eia_demand_forecast_mw",
                "prev_hour_raw_mw",
                "next_hour_raw_mw",
                "category",
                "exclusion_reason",
            )
            if column in excluded_rows.columns
        ]
        st.dataframe(
            excluded_rows[visible_columns],
            hide_index=True,
            column_config={
                "demand_raw_mw": st.column_config.NumberColumn(
                    "Raw source demand (MW)", format="%,.0f"
                ),
                "eia_demand_forecast_mw": st.column_config.NumberColumn(
                    "EIA forecast reference (MW)", format="%,.0f"
                ),
                "prev_hour_raw_mw": st.column_config.NumberColumn(
                    "Prior raw hour (MW)", format="%,.0f"
                ),
                "next_hour_raw_mw": st.column_config.NumberColumn(
                    "Next raw hour (MW)", format="%,.0f"
                ),
            },
            alt=(
                "Nine out-of-domain PJM demand observations preserved in the source "
                "and excluded from model targets"
            ),
        )
        st.caption(
            "The EIA forecast and neighboring values are diagnostics only. None is substituted "
            "for the excluded target."
        )

with st.card(
    "Source vintages",
    icon=":material/fact_check:",
    caption="Per-file SHA-256 and revision metadata from the verified source manifest",
):
    files = pd.DataFrame(quality_data["source_files"])
    columns = [
        column
        for column in (
            "file",
            "last_updated",
            "last_revised",
            "size_bytes",
            "sha256",
            "region_rows",
            "missing_demand",
            "domain_bound_excluded",
        )
        if column in files.columns
    ]
    st.dataframe(
        files[columns],
        hide_index=True,
        column_config={
            "size_bytes": st.column_config.NumberColumn("Source bytes", format="%,d"),
            "region_rows": st.column_config.NumberColumn("PJM rows", format="%,d"),
            "missing_demand": st.column_config.NumberColumn("Blank demand", format="%d"),
            "domain_bound_excluded": st.column_config.NumberColumn("Out-of-domain", format="%d"),
        },
        alt=(
            "EIA source file names, update and revision timestamps, checksums, "
            "and PJM data-quality counts"
        ),
    )

with st.card(
    "Forecast method",
    icon=":material/function:",
    caption=(
        "A chronological, origin-safe residual model evaluated against seasonal-naive baselines"
    ),
):
    st.markdown(
        f"- **Candidate:** `{catalog['selected_model']}` predicts adjustments to a "
        "seasonal-naive 24-hour anchor using calendar, lag, and rolling history "
        "features available at the origin.\n"
        "- **Chronological split:** 2019–2022 train, 2023 validation/model selection and interval "
        "calibration, 2024 held-out test.\n"
        "- **Forecast range:** empirical horizon-specific residual quantiles; "
        "observed test coverage is reported separately from nominal coverage.\n"
        "- **Scenario lever:** the load-shift control multiplies the model forecast only for "
        "scenario exploration; it is neither a causal estimate nor a new model prediction.\n"
        "- **Limitations:** no weather, holiday, or fuel-mix features; one balancing authority; "
        "static EIA archive rather than a live feed."
    )
    st.caption(
        f"Model version `{catalog['model_version']}` · fitted {catalog['trained_at_utc']} · "
        f"available UTC range {catalog['available_range']['start_utc']} to "
        f"{catalog['available_range']['end_utc']}."
    )
