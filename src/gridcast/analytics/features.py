"""Origin-safe feature engineering shared between evaluation and live inference.

Every lag, seasonal anchor, and rolling summary for forecast pair (origin t0, horizon h)
reads exclusively from indices <= t0 on the strict hourly UTC grid. No interpolation is
performed; missing/invalid values remain NaN and are explicitly flagged and excluded where
required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
import polars as pl

LAGS: tuple[int, ...] = (0, 1, 2, 3, 6, 12, 24, 48, 72, 168, 336)
MIN_ORIGIN_HISTORY_HOURS = 168

FEATURE_COLUMNS: tuple[str, ...] = (
    "horizon_hours",
    "target_hour_sin",
    "target_hour_cos",
    "target_dow_sin",
    "target_dow_cos",
    "target_doy_sin",
    "target_doy_cos",
    "target_month_sin",
    "target_month_cos",
    "target_is_weekend",
    "origin_hour_sin",
    "origin_hour_cos",
    "lag_0",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "lag_24",
    "lag_48",
    "lag_72",
    "lag_168",
    "lag_336",
    "anchor_prev_day",
    "anchor_prev_week",
    "anchor_prev_2week",
    "diff_1",
    "diff_24",
    "diff_168",
    "anchor_day_minus_week",
    "anchor_week_minus_2week",
    "roll_mean_6",
    "roll_std_6",
    "roll_mean_24",
    "roll_std_24",
    "roll_min_24",
    "roll_max_24",
    "roll_mean_168",
    "roll_std_168",
)


@dataclass(frozen=True)
class HourlySeries:
    """Contiguous hourly UTC grid aligned at integer index positions.

    Any missing UTC hour in the source is represented by NaN (never interpolated).
    """

    start_utc: datetime
    timestamps: np.ndarray  # numpy datetime64[us], naive UTC
    demand: np.ndarray  # float64 with NaN for missing/excluded observations
    ts_to_idx: dict[datetime, int]

    def __len__(self) -> int:
        return int(self.demand.shape[0])

    @property
    def end_utc(self) -> datetime:
        return self.start_utc + timedelta(hours=len(self) - 1)


def build_hourly_series(df: pl.DataFrame) -> HourlySeries:
    """Project validated observations onto a strict, contiguous 1-hour UTC grid."""
    if df.height == 0:
        raise ValueError("Cannot build hourly series from an empty dataframe")
    ordered = df.sort("utc_time_end_of_hour")
    ts_list: list[datetime] = ordered["utc_time_end_of_hour"].to_list()
    start_utc = ts_list[0]
    end_utc = ts_list[-1]
    span_hours = int((end_utc - start_utc).total_seconds() // 3600) + 1

    demand = np.full(span_hours, np.nan, dtype=np.float64)
    vals = ordered["demand_mw"].to_list()
    is_valid = ordered["is_valid_observation"].to_list()
    for ts, val, valid in zip(ts_list, vals, is_valid, strict=True):
        delta_s = (ts - start_utc).total_seconds()
        if delta_s % 3600 != 0:
            raise ValueError(f"Timestamp not aligned to hourly UTC grid: {ts.isoformat()}")
        idx = int(delta_s // 3600)
        if valid and val is not None:
            demand[idx] = float(val)

    all_ts = np.array(
        [np.datetime64(start_utc + timedelta(hours=i), "us") for i in range(span_hours)]
    )
    ts_to_idx = {start_utc + timedelta(hours=i): i for i in range(span_hours)}
    return HourlySeries(start_utc=start_utc, timestamps=all_ts, demand=demand, ts_to_idx=ts_to_idx)


def seasonal_anchor_offset(horizon_hours: int, period_hours: int) -> int:
    """Return smallest multiple of period_hours >= horizon_hours.

    Guarantees target_idx - offset = origin_idx + horizon_hours - offset <= origin_idx.
    """
    return period_hours * math.ceil(horizon_hours / period_hours)


def _rolling_strict(
    values: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal rolling mean/std/min/max over [i - window + 1, ..., i].

    Returns NaN whenever any observation inside the window is NaN (no imputation).
    """
    n = values.shape[0]
    out_mean = np.full(n, np.nan, dtype=np.float64)
    out_std = np.full(n, np.nan, dtype=np.float64)
    out_min = np.full(n, np.nan, dtype=np.float64)
    out_max = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return out_mean, out_std, out_min, out_max

    windows = np.lib.stride_tricks.sliding_window_view(values, window_shape=window)
    valid_mask = ~np.isnan(windows).any(axis=1)
    if valid_mask.any():
        vw = windows[valid_mask]
        offset = window - 1
        idx = np.flatnonzero(valid_mask) + offset
        out_mean[idx] = vw.mean(axis=1)
        out_std[idx] = vw.std(axis=1)
        out_min[idx] = vw.min(axis=1)
        out_max[idx] = vw.max(axis=1)
    return out_mean, out_std, out_min, out_max


def precompute_origin_table(series: HourlySeries) -> dict[str, np.ndarray]:
    """Precompute strictly causal origin-level arrays indexed by origin_idx.

    Every element at index i depends solely on demand[0..i] and calendar(timestamp[i]).
    """
    demand = series.demand
    n = len(demand)
    table: dict[str, np.ndarray] = {}

    for lag in LAGS:
        arr = np.full(n, np.nan, dtype=np.float64)
        if lag < n:
            arr[lag:] = demand[: n - lag]
        table[f"lag_{lag}"] = arr

    table["diff_1"] = table["lag_0"] - table["lag_1"]
    table["diff_24"] = table["lag_0"] - table["lag_24"]
    table["diff_168"] = table["lag_0"] - table["lag_168"]

    m6, s6, _, _ = _rolling_strict(demand, 6)
    m24, s24, mn24, mx24 = _rolling_strict(demand, 24)
    m168, s168, _, _ = _rolling_strict(demand, 168)
    table["roll_mean_6"] = m6
    table["roll_std_6"] = s6
    table["roll_mean_24"] = m24
    table["roll_std_24"] = s24
    table["roll_min_24"] = mn24
    table["roll_max_24"] = mx24
    table["roll_mean_168"] = m168
    table["roll_std_168"] = s168

    # Calendar arrays for every timestamp on the hourly UTC grid
    hours = np.empty(n, dtype=np.float64)
    dows = np.empty(n, dtype=np.float64)
    doys = np.empty(n, dtype=np.float64)
    months = np.empty(n, dtype=np.float64)
    for i in range(n):
        dt = series.start_utc + timedelta(hours=i)
        hours[i] = dt.hour
        dows[i] = dt.weekday()
        doys[i] = dt.timetuple().tm_yday
        months[i] = dt.month

    table["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    table["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
    table["dow_sin"] = np.sin(2.0 * np.pi * dows / 7.0)
    table["dow_cos"] = np.cos(2.0 * np.pi * dows / 7.0)
    table["doy_sin"] = np.sin(2.0 * np.pi * doys / 365.25)
    table["doy_cos"] = np.cos(2.0 * np.pi * doys / 365.25)
    table["month_sin"] = np.sin(2.0 * np.pi * (months - 1.0) / 12.0)
    table["month_cos"] = np.cos(2.0 * np.pi * (months - 1.0) / 12.0)
    table["is_weekend"] = (dows >= 5.0).astype(np.float64)
    return table


def _calendar_features_for_dt(
    dt: datetime,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    hour = float(dt.hour)
    dow = float(dt.weekday())
    doy = float(dt.timetuple().tm_yday)
    month = float(dt.month)
    return (
        math.sin(2.0 * math.pi * hour / 24.0),
        math.cos(2.0 * math.pi * hour / 24.0),
        math.sin(2.0 * math.pi * dow / 7.0),
        math.cos(2.0 * math.pi * dow / 7.0),
        math.sin(2.0 * math.pi * doy / 365.25),
        math.cos(2.0 * math.pi * doy / 365.25),
        math.sin(2.0 * math.pi * (month - 1.0) / 12.0),
        math.cos(2.0 * math.pi * (month - 1.0) / 12.0),
        1.0 if dow >= 5.0 else 0.0,
    )


def build_feature_matrix(
    series: HourlySeries,
    origin_table: dict[str, np.ndarray],
    origin_indices: np.ndarray,
    horizons: np.ndarray,
    *,
    require_target: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Build origin-safe feature matrix for (origin_idx, horizon) pairs.

    Returns:
        X: float32 array of shape (n_valid, len(FEATURE_COLUMNS))
        y_true: float64 array of shape (n_valid,) (NaN if require_target=False and beyond end)
        anchor_day: float64 array of shape (n_valid,) (seasonal-naive 24h baseline)
        anchor_week: float64 array of shape (n_valid,) (seasonal-naive 168h baseline)
        valid_mask: bool array of shape (len(origin_indices),)
        exclusions: count breakdown by exclusion reason
    """
    n_series = len(series)
    origin_indices = np.asarray(origin_indices, dtype=np.int64)
    horizons = np.asarray(horizons, dtype=np.int64)
    m = origin_indices.shape[0]
    if horizons.shape[0] != m:
        raise ValueError("origin_indices and horizons must have the same length")

    target_idx = origin_indices + horizons
    demand = series.demand

    # Compute exact seasonal anchor indices strictly <= origin_idx
    day_offsets = np.array([seasonal_anchor_offset(int(h), 24) for h in horizons], dtype=np.int64)
    week_offsets = np.array([seasonal_anchor_offset(int(h), 168) for h in horizons], dtype=np.int64)
    week2_offsets = np.array(
        [seasonal_anchor_offset(int(h), 336) for h in horizons], dtype=np.int64
    )

    anchor_day_idx = target_idx - day_offsets
    anchor_week_idx = target_idx - week_offsets
    anchor_2week_idx = target_idx - week2_offsets

    # Strictly verify no future leakage in index math
    if np.any(anchor_day_idx > origin_indices) or np.any(anchor_week_idx > origin_indices):
        raise AssertionError("Leakage guard violated: seasonal anchor index exceeds origin")

    def _safe_lookup(indices: np.ndarray) -> np.ndarray:
        out = np.full(indices.shape[0], np.nan, dtype=np.float64)
        ok = (indices >= 0) & (indices < n_series)
        out[ok] = demand[indices[ok]]
        return out

    lag_0_vals = origin_table["lag_0"][origin_indices]
    anchor_day_vals = _safe_lookup(anchor_day_idx)
    anchor_week_vals = _safe_lookup(anchor_week_idx)
    anchor_2week_vals = _safe_lookup(anchor_2week_idx)
    target_vals = _safe_lookup(target_idx)

    # Explicit, mutually exclusive primary exclusion reason accounting
    reason_insufficient_hist = origin_indices < MIN_ORIGIN_HISTORY_HOURS
    reason_missing_origin = ~reason_insufficient_hist & np.isnan(lag_0_vals)
    reason_missing_anchor = (
        ~reason_insufficient_hist
        & ~reason_missing_origin
        & (np.isnan(anchor_day_vals) | np.isnan(anchor_week_vals))
    )
    if require_target:
        reason_missing_target = (
            ~reason_insufficient_hist
            & ~reason_missing_origin
            & ~reason_missing_anchor
            & np.isnan(target_vals)
        )
    else:
        reason_missing_target = np.zeros(m, dtype=bool)

    valid_mask = ~(
        reason_insufficient_hist
        | reason_missing_origin
        | reason_missing_anchor
        | reason_missing_target
    )

    exclusions = {
        "total_candidate_pairs": int(m),
        "valid_pairs": int(valid_mask.sum()),
        "excluded_insufficient_history": int(reason_insufficient_hist.sum()),
        "excluded_missing_origin_demand": int(reason_missing_origin.sum()),
        "excluded_missing_core_anchor_lag": int(reason_missing_anchor.sum()),
        "excluded_missing_target_demand": int(reason_missing_target.sum()),
    }

    vi = origin_indices[valid_mask]
    vh = horizons[valid_mask]
    vt = target_idx[valid_mask]
    k = vi.shape[0]

    # Target calendar features work even for target_idx >= len(series) (live future horizon!)
    th_sin = np.empty(k, dtype=np.float64)
    th_cos = np.empty(k, dtype=np.float64)
    td_sin = np.empty(k, dtype=np.float64)
    td_cos = np.empty(k, dtype=np.float64)
    ty_sin = np.empty(k, dtype=np.float64)
    ty_cos = np.empty(k, dtype=np.float64)
    tm_sin = np.empty(k, dtype=np.float64)
    tm_cos = np.empty(k, dtype=np.float64)
    t_wknd = np.empty(k, dtype=np.float64)

    in_bounds = vt < n_series
    if in_bounds.any():
        it = vt[in_bounds]
        th_sin[in_bounds] = origin_table["hour_sin"][it]
        th_cos[in_bounds] = origin_table["hour_cos"][it]
        td_sin[in_bounds] = origin_table["dow_sin"][it]
        td_cos[in_bounds] = origin_table["dow_cos"][it]
        ty_sin[in_bounds] = origin_table["doy_sin"][it]
        ty_cos[in_bounds] = origin_table["doy_cos"][it]
        tm_sin[in_bounds] = origin_table["month_sin"][it]
        tm_cos[in_bounds] = origin_table["month_cos"][it]
        t_wknd[in_bounds] = origin_table["is_weekend"][it]

    if (~in_bounds).any():
        for pos in np.flatnonzero(~in_bounds):
            dt = series.start_utc + timedelta(hours=int(vt[pos]))
            (
                th_sin[pos],
                th_cos[pos],
                td_sin[pos],
                td_cos[pos],
                ty_sin[pos],
                ty_cos[pos],
                tm_sin[pos],
                tm_cos[pos],
                t_wknd[pos],
            ) = _calendar_features_for_dt(dt)

    a_day = anchor_day_vals[valid_mask]
    a_week = anchor_week_vals[valid_mask]
    a_2week = anchor_2week_vals[valid_mask]

    cols = [
        vh.astype(np.float64),
        th_sin,
        th_cos,
        td_sin,
        td_cos,
        ty_sin,
        ty_cos,
        tm_sin,
        tm_cos,
        t_wknd,
        origin_table["hour_sin"][vi],
        origin_table["hour_cos"][vi],
        origin_table["lag_0"][vi],
        origin_table["lag_1"][vi],
        origin_table["lag_2"][vi],
        origin_table["lag_3"][vi],
        origin_table["lag_6"][vi],
        origin_table["lag_12"][vi],
        origin_table["lag_24"][vi],
        origin_table["lag_48"][vi],
        origin_table["lag_72"][vi],
        origin_table["lag_168"][vi],
        origin_table["lag_336"][vi],
        a_day,
        a_week,
        a_2week,
        origin_table["diff_1"][vi],
        origin_table["diff_24"][vi],
        origin_table["diff_168"][vi],
        a_day - a_week,
        a_week - a_2week,
        origin_table["roll_mean_6"][vi],
        origin_table["roll_std_6"][vi],
        origin_table["roll_mean_24"][vi],
        origin_table["roll_std_24"][vi],
        origin_table["roll_min_24"][vi],
        origin_table["roll_max_24"][vi],
        origin_table["roll_mean_168"][vi],
        origin_table["roll_std_168"][vi],
    ]
    x_mat = np.column_stack(cols).astype(np.float32)
    return x_mat, target_vals[valid_mask], a_day, a_week, valid_mask, exclusions


def build_forecast_features_for_origin(
    series: HourlySeries,
    origin_table: dict[str, np.ndarray],
    origin_ts: datetime,
    horizon_hours: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, str]]]:
    """Build inference feature rows for one origin timestamp and horizons 1..horizon_hours.

    Returns excluded step reasons explicitly instead of interpolating missing anchor lags.
    """
    if origin_ts not in series.ts_to_idx:
        raise KeyError(f"Origin timestamp not found in hourly series: {origin_ts.isoformat()}")
    origin_idx = series.ts_to_idx[origin_ts]
    horizons = np.arange(1, horizon_hours + 1, dtype=np.int64)
    origin_indices = np.full(horizon_hours, origin_idx, dtype=np.int64)

    x_mat, y_true, a_day, a_week, valid_mask, _ = build_feature_matrix(
        series,
        origin_table,
        origin_indices,
        horizons,
        require_target=False,
    )

    excluded_steps: list[dict[str, str]] = []
    if not valid_mask.all():
        for i, ok in enumerate(valid_mask):
            if not ok:
                h = int(horizons[i])
                target_ts = origin_ts + timedelta(hours=h)
                if origin_idx < MIN_ORIGIN_HISTORY_HOURS:
                    reason = "insufficient_history"
                elif math.isnan(float(origin_table["lag_0"][origin_idx])):
                    reason = "missing_origin_demand"
                else:
                    reason = "missing_core_anchor_lag"
                excluded_steps.append(
                    {
                        "horizon_hours": str(h),
                        "target_utc": target_ts.isoformat(),
                        "reason": reason,
                    }
                )
    return (
        x_mat,
        horizons[valid_mask],
        y_true,
        a_day,
        a_week,
        excluded_steps,
    )
