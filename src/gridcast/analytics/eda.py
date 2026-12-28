"""Exploratory data analysis summary for validated EIA-930 PJM hourly load."""

from __future__ import annotations

from typing import Any

import polars as pl


def compute_eda_summary(df: pl.DataFrame, source_manifest: dict[str, Any]) -> dict[str, Any]:
    """Compute EDA statistics, missingness breakdown, and seasonal profiles.

    All distributional summaries use strictly valid observations (`is_valid_observation == True`).
    No values are interpolated.
    """
    valid = df.filter(pl.col("is_valid_observation") & pl.col("demand_mw").is_not_null())
    demand = valid["demand_mw"]

    # Yearly breakdown across all rows (including excluded)
    yearly_rows = (
        df.with_columns(pl.col("utc_time_end_of_hour").dt.year().alias("year"))
        .group_by("year")
        .agg(
            pl.len().alias("total_rows"),
            pl.col("is_valid_observation").sum().alias("valid_rows"),
            (pl.col("exclusion_reason") == "missing_demand").sum().alias("missing_demand"),
            (pl.col("exclusion_reason") == "non_positive_demand")
            .sum()
            .alias("non_positive_demand"),
            pl.col("exclusion_reason")
            .is_in(["exceeds_max_domain_mw", "implausible_spike_vs_forecast_and_local_median"])
            .sum()
            .alias("domain_bound_excluded"),
            pl.col("demand_mw").min().alias("valid_min_mw"),
            pl.col("demand_mw").mean().alias("valid_mean_mw"),
            pl.col("demand_mw").median().alias("valid_median_mw"),
            pl.col("demand_mw").max().alias("valid_max_mw"),
        )
        .sort("year")
        .to_dicts()
    )

    # Monthly seasonal profile (valid rows only)
    monthly_profile = (
        valid.with_columns(pl.col("utc_time_end_of_hour").dt.month().alias("month"))
        .group_by("month")
        .agg(
            pl.len().alias("count"),
            pl.col("demand_mw").mean().alias("mean_mw"),
            pl.col("demand_mw").median().alias("median_mw"),
            pl.col("demand_mw").quantile(0.95).alias("p95_mw"),
            pl.col("demand_mw").max().alias("max_mw"),
        )
        .sort("month")
        .to_dicts()
    )

    # Hourly UTC diurnal profile (valid rows only)
    hourly_profile = (
        valid.with_columns(pl.col("utc_time_end_of_hour").dt.hour().alias("utc_hour"))
        .group_by("utc_hour")
        .agg(
            pl.len().alias("count"),
            pl.col("demand_mw").mean().alias("mean_mw"),
            pl.col("demand_mw").median().alias("median_mw"),
            pl.col("demand_mw").quantile(0.95).alias("p95_mw"),
        )
        .sort("utc_hour")
        .to_dicts()
    )

    # Day-of-week profile (Polars weekday: 1=Mon .. 7=Sun)
    weekday_names = {
        1: "Mon",
        2: "Tue",
        3: "Wed",
        4: "Thu",
        5: "Fri",
        6: "Sat",
        7: "Sun",
    }
    weekday_raw = (
        valid.with_columns(pl.col("utc_time_end_of_hour").dt.weekday().alias("weekday"))
        .group_by("weekday")
        .agg(
            pl.len().alias("count"),
            pl.col("demand_mw").mean().alias("mean_mw"),
            pl.col("demand_mw").median().alias("median_mw"),
        )
        .sort("weekday")
        .to_dicts()
    )
    weekday_profile = [
        {
            "weekday": int(r["weekday"]),
            "day_name": weekday_names[int(r["weekday"])],
            "count": int(r["count"]),
            "mean_mw": round(float(r["mean_mw"]), 2),
            "median_mw": round(float(r["median_mw"]), 2),
        }
        for r in weekday_raw
    ]

    # Longest contiguous missing/excluded streak length (hours)
    streaks: list[int] = []
    current = 0
    for is_valid in df["is_valid_observation"].to_list():
        if not is_valid:
            current += 1
        elif current > 0:
            streaks.append(current)
            current = 0
    if current > 0:
        streaks.append(current)

    # EIA-reported forecast comparison (reference diagnostic only, never used as model feature)
    fc_valid = valid.filter(pl.col("eia_demand_forecast_mw").is_not_null())
    if fc_valid.height > 0:
        fc_err = (fc_valid["demand_mw"] - fc_valid["eia_demand_forecast_mw"]).abs()
        eia_ref = {
            "rows_compared": int(fc_valid.height),
            "mae_mw": round(float(fc_err.mean()), 2),
            "rmse_mw": round(float(((fc_err**2).mean()) ** 0.5), 2),
            "note": (
                "Reference diagnostic comparing valid Demand (MW) against EIA's published "
                "Demand Forecast (MW). Not used as a feature in GridCast models."
            ),
        }
    else:
        eia_ref = None

    def _round_dict(row: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, float):
                out[k] = round(v, 2)
            elif v is None:
                out[k] = None
            else:
                out[k] = int(v)
        return out

    return {
        "region": source_manifest["region"],
        "unit": source_manifest["unit"],
        "time_basis": source_manifest["time_basis"],
        "domain_bounds": source_manifest["domain_bounds"],
        "quality_summary": {
            k: source_manifest["quality"][k]
            for k in (
                "total_rows",
                "valid_rows",
                "total_excluded_rows",
                "raw_missing_demand_count",
                "non_positive_demand_count",
                "domain_bound_excluded_count",
                "sentinel_scale_gt_1m_mw_count",
                "upper_bound_200k_to_1m_mw_count",
                "utc_gap_event_count",
                "missing_utc_interval_count",
                "repeated_local_time_count",
                "hour_number_25_count",
                "observed_utc_min",
                "observed_utc_max",
                "raw_demand_min_mw",
                "raw_demand_max_mw",
                "valid_demand_min_mw",
                "valid_demand_max_mw",
            )
        },
        "excluded_streak_stats": {
            "num_streaks": len(streaks),
            "max_streak_hours": max(streaks) if streaks else 0,
            "streaks_ge_6h": sum(1 for s in streaks if s >= 6),
        },
        "valid_distribution": {
            "count": int(demand.len()),
            "mean_mw": round(float(demand.mean()), 2),
            "std_mw": round(float(demand.std()), 2),
            "min_mw": round(float(demand.min()), 2),
            "p01_mw": round(float(demand.quantile(0.01)), 2),
            "p05_mw": round(float(demand.quantile(0.05)), 2),
            "p25_mw": round(float(demand.quantile(0.25)), 2),
            "median_mw": round(float(demand.median()), 2),
            "p75_mw": round(float(demand.quantile(0.75)), 2),
            "p95_mw": round(float(demand.quantile(0.95)), 2),
            "p99_mw": round(float(demand.quantile(0.99)), 2),
            "max_mw": round(float(demand.max()), 2),
        },
        "yearly_breakdown": [_round_dict(r) for r in yearly_rows],
        "monthly_profile_utc": [_round_dict(r) for r in monthly_profile],
        "hourly_profile_utc": [_round_dict(r) for r in hourly_profile],
        "weekday_profile_utc": weekday_profile,
        "eia_published_forecast_reference": eia_ref,
        "domain_excluded_rows": source_manifest["quality"]["domain_excluded_rows"],
        "borderline_retained_rows_gt_170k_mw": source_manifest["quality"][
            "borderline_retained_rows_gt_170k_mw"
        ],
    }
