"""Tests for origin-safe features, leakage guards, missing-window exclusions, and metrics."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from gridcast.analytics.features import (
    FEATURE_COLUMNS,
    build_feature_matrix,
    build_forecast_features_for_origin,
    build_hourly_series,
    precompute_origin_table,
    seasonal_anchor_offset,
)
from gridcast.analytics.modeling import (
    apply_intervals,
    calibrate_residual_intervals,
    compute_regression_metrics,
)


def _make_hourly_df(n_hours: int, *, missing_indices: set[int] | None = None) -> pl.DataFrame:
    start = datetime(2024, 1, 1, 0, 0, 0)
    missing = missing_indices or set()
    rows = []
    for i in range(n_hours):
        ts = start + timedelta(hours=i)
        is_valid = i not in missing
        val = 80_000.0 + 10_000.0 * np.sin(2.0 * np.pi * i / 24.0) + (i % 7) * 500.0
        rows.append(
            {
                "utc_time_end_of_hour": ts,
                "demand_mw": float(val) if is_valid else None,
                "is_valid_observation": is_valid,
                "exclusion_reason": None if is_valid else "missing_demand",
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "utc_time_end_of_hour": pl.Datetime("us"),
            "demand_mw": pl.Float64,
            "is_valid_observation": pl.Boolean,
            "exclusion_reason": pl.Utf8,
        },
    )


def test_seasonal_anchor_offset_never_leaks_future() -> None:
    for h in range(1, 49):
        off_day = seasonal_anchor_offset(h, 24)
        off_week = seasonal_anchor_offset(h, 168)
        assert h - off_day <= 0
        assert h - off_week <= 0
        assert off_day % 24 == 0
        assert off_week % 168 == 0


def test_feature_matrix_is_invariant_to_future_perturbations() -> None:
    n_hours = 500
    origin_idx = 400
    df_a = _make_hourly_df(n_hours)
    s_a = build_hourly_series(df_a)
    t_a = precompute_origin_table(s_a)
    origin_ts = s_a.start_utc + timedelta(hours=origin_idx)

    x_a, h_a, _, ad_a, aw_a, excl_a = build_forecast_features_for_origin(
        s_a, t_a, origin_ts, horizon_hours=48
    )

    # Corrupt EVERY timestamp strictly after origin_ts
    df_b = df_a.with_columns(
        pl.when(pl.col("utc_time_end_of_hour") > origin_ts)
        .then(pl.lit(999_999.0))
        .otherwise(pl.col("demand_mw"))
        .alias("demand_mw")
    )
    s_b = build_hourly_series(df_b)
    t_b = precompute_origin_table(s_b)
    x_b, h_b, _, ad_b, aw_b, excl_b = build_forecast_features_for_origin(
        s_b, t_b, origin_ts, horizon_hours=48
    )

    assert x_a.shape == (48, len(FEATURE_COLUMNS))
    assert not excl_a and not excl_b
    np.testing.assert_array_equal(h_a, h_b)
    np.testing.assert_array_equal(x_a, x_b)
    np.testing.assert_array_equal(ad_a, ad_b)
    np.testing.assert_array_equal(aw_a, aw_b)


def test_missing_observations_exclude_windows_and_keep_rolling_strict() -> None:
    # Missing observation at origin 300 and at target 305
    df = _make_hourly_df(400, missing_indices={300, 305})
    series = build_hourly_series(df)
    table = precompute_origin_table(series)

    # Strict rolling 24h window containing NaN at 300/305 must stay NaN until [306..329]
    assert np.isnan(table["roll_mean_24"][300])
    assert np.isnan(table["roll_mean_24"][310])
    assert np.isnan(table["roll_mean_24"][328])
    assert np.isfinite(table["roll_mean_24"][329])

    # idx 100 < 168, origin 300 missing, target 305 missing vs valid 306
    origins = np.array([100, 300, 304, 304], dtype=np.int64)
    horizons = np.array([1, 1, 1, 2], dtype=np.int64)
    _, _, _, _, valid_mask, excl = build_feature_matrix(
        series, table, origins, horizons, require_target=True
    )
    assert valid_mask.tolist() == [False, False, False, True]
    assert excl["excluded_insufficient_history"] == 1
    assert excl["excluded_missing_origin_demand"] == 1
    assert excl["excluded_missing_target_demand"] == 1
    assert excl["valid_pairs"] == 1


def test_metrics_and_intervals_exact_reconciliation() -> None:
    origins = np.array([0, 0, 1, 1], dtype=np.int64)
    horizons = np.array([1, 2, 1, 2], dtype=np.int64)
    y_true = np.array([100.0, 120.0, 110.0, 130.0])
    y_pred = np.array([102.0, 116.0, 109.0, 135.0])
    # Abs errors: 2, 4, 1, 5 -> MAE = 3.0
    # Sq errors: 4, 16, 1, 25 -> RMSE = sqrt(11.5)
    m = compute_regression_metrics(
        y_true,
        y_pred,
        origins,
        horizons,
        mase_scale_24_mw=6.0,
        mase_scale_168_mw=12.0,
    )
    assert m["n_predictions"] == 4
    assert m["mae_mw"] == pytest.approx(3.0)
    assert m["rmse_mw"] == pytest.approx(np.sqrt(11.5), abs=0.01)
    assert m["mase_24"] == pytest.approx(0.5)
    assert m["mase_168"] == pytest.approx(0.25)

    quantiles = calibrate_residual_intervals(
        np.repeat([1, 2], 40),
        np.full(80, 100.0),
        np.full(80, 100.0) + np.tile(np.linspace(-10.0, 10.0, 40), 2),
    )
    l80, u80, l90, u90 = apply_intervals(np.array([100.0, 100.0]), np.array([1, 2]), quantiles)
    assert (l90 <= l80).all()
    assert (u80 <= u90).all()
