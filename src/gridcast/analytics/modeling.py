"""Baselines, gradient-boosted candidates, conformal intervals, and rolling-origin evaluation."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

from gridcast.analytics.features import (
    FEATURE_COLUMNS,
    HourlySeries,
    build_feature_matrix,
    precompute_origin_table,
)
from gridcast.config import (
    DEFAULT_HORIZON_HOURS,
    MAX_HORIZON_HOURS,
    MODEL_VERSION_PREFIX,
    SplitConfig,
)

# Optional XGBoost import — surfaced explicitly in metadata rather than hidden.
try:
    import xgboost as xgb

    XGBOOST_AVAILABLE = True
    XGBOOST_VERSION: str | None = getattr(xgb, "__version__", "unknown")
    XGBOOST_IMPORT_ERROR: str | None = None
except ImportError as exc:  # pragma: no cover - environment dependent
    xgb = None
    XGBOOST_AVAILABLE = False
    XGBOOST_VERSION = None
    XGBOOST_IMPORT_ERROR = str(exc)

MODEL_TRAINING_MEAN = "training_mean"
MODEL_SEASONAL_NAIVE_24 = "seasonal_naive_24h"
MODEL_SEASONAL_NAIVE_168 = "seasonal_naive_168h"
MODEL_SKLEARN_HGB = "sklearn_hgb_residual"
MODEL_XGBOOST = "xgboost_residual"


def _parse_iso_naive_utc(iso_str: str) -> datetime:
    dt = datetime.fromisoformat(iso_str)
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def compute_mase_denominators(
    series: HourlySeries,
    train_start_utc: datetime,
    train_end_utc: datetime,
) -> dict[str, float]:
    """Compute Hyndman-Koehler seasonal MASE scale denominators strictly on train."""
    start_idx = max(0, int((train_start_utc - series.start_utc).total_seconds() // 3600))
    end_idx = min(len(series) - 1, int((train_end_utc - series.start_utc).total_seconds() // 3600))
    train_vals = series.demand[start_idx : end_idx + 1]

    def _naive_mae(lag: int) -> float:
        diffs = np.abs(train_vals[lag:] - train_vals[:-lag])
        valid = diffs[~np.isnan(diffs)]
        if valid.size == 0:
            raise ValueError(f"Insufficient valid pairs in training split for MASE lag {lag}")
        return float(valid.mean())

    return {
        "mase_scale_24_mw": _naive_mae(24),
        "mase_scale_168_mw": _naive_mae(168),
        "train_mean_mw": float(np.nanmean(train_vals)),
        "train_valid_count": int(np.sum(~np.isnan(train_vals))),
    }


def _compute_peak_metrics(
    origins: np.ndarray,
    horizons: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    window_size: int = DEFAULT_HORIZON_HOURS,
) -> dict[str, float | int | None]:
    """Compute daily peak-load magnitude and peak-hour timing errors over complete windows."""
    if origins.size == 0:
        return {
            "complete_windows": 0,
            "peak_load_mae_mw": None,
            "peak_load_bias_mw": None,
            "peak_hour_timing_mae_hours": None,
            "peak_hour_exact_match_rate": None,
        }
    grouped: dict[int, list[tuple[int, float, float]]] = {}
    for o, h, yt, yp in zip(
        origins.tolist(), horizons.tolist(), y_true.tolist(), y_pred.tolist(), strict=True
    ):
        grouped.setdefault(o, []).append((h, yt, yp))

    abs_peak_errs: list[float] = []
    signed_peak_errs: list[float] = []
    timing_errs: list[float] = []
    exact_matches = 0
    for rows in grouped.values():
        if len(rows) != window_size:
            continue
        rows.sort(key=lambda r: r[0])
        true_arr = np.array([r[1] for r in rows], dtype=np.float64)
        pred_arr = np.array([r[2] for r in rows], dtype=np.float64)
        true_peak_idx = int(np.argmax(true_arr))
        pred_peak_idx = int(np.argmax(pred_arr))
        peak_err = float(pred_arr[pred_peak_idx] - true_arr[true_peak_idx])
        abs_peak_errs.append(abs(peak_err))
        signed_peak_errs.append(peak_err)
        timing_errs.append(float(abs(pred_peak_idx - true_peak_idx)))
        if pred_peak_idx == true_peak_idx:
            exact_matches += 1

    n_win = len(abs_peak_errs)
    if n_win == 0:
        return {
            "complete_windows": 0,
            "peak_load_mae_mw": None,
            "peak_load_bias_mw": None,
            "peak_hour_timing_mae_hours": None,
            "peak_hour_exact_match_rate": None,
        }
    return {
        "complete_windows": n_win,
        "peak_load_mae_mw": round(float(np.mean(abs_peak_errs)), 2),
        "peak_load_bias_mw": round(float(np.mean(signed_peak_errs)), 2),
        "peak_hour_timing_mae_hours": round(float(np.mean(timing_errs)), 3),
        "peak_hour_exact_match_rate": round(exact_matches / n_win, 4),
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    origins: np.ndarray,
    horizons: np.ndarray,
    *,
    mase_scale_24_mw: float,
    mase_scale_168_mw: float,
    lower_80: np.ndarray | None = None,
    upper_80: np.ndarray | None = None,
    lower_90: np.ndarray | None = None,
    upper_90: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute point forecast, peak-hour, and optional interval coverage metrics."""
    if y_true.size == 0:
        raise ValueError("Cannot compute metrics on an empty evaluation array")
    err = y_pred - y_true
    abs_err = np.abs(err)
    mae = float(abs_err.mean())
    rmse = float(np.sqrt((err**2).mean()))
    bias = float(err.mean())
    mape = float((abs_err / np.maximum(np.abs(y_true), 1.0)).mean() * 100.0)
    out: dict[str, Any] = {
        "n_predictions": int(y_true.size),
        "mae_mw": round(mae, 2),
        "rmse_mw": round(rmse, 2),
        "bias_mw": round(bias, 2),
        "mape_pct": round(mape, 3),
        "mase_24": round(mae / mase_scale_24_mw, 4),
        "mase_168": round(mae / mase_scale_168_mw, 4),
        "peak_metrics": _compute_peak_metrics(origins, horizons, y_true, y_pred),
    }
    if lower_80 is not None and upper_80 is not None:
        cov80 = float(((y_true >= lower_80) & (y_true <= upper_80)).mean())
        wid80 = float((upper_80 - lower_80).mean())
        out["interval_80"] = {
            "nominal_coverage": 0.80,
            "empirical_coverage": round(cov80, 4),
            "mean_width_mw": round(wid80, 2),
        }
    if lower_90 is not None and upper_90 is not None:
        cov90 = float(((y_true >= lower_90) & (y_true <= upper_90)).mean())
        wid90 = float((upper_90 - lower_90).mean())
        out["interval_90"] = {
            "nominal_coverage": 0.90,
            "empirical_coverage": round(cov90, 4),
            "mean_width_mw": round(wid90, 2),
        }
    return out


def compute_horizon_breakdown(
    horizons: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    anchor_day: np.ndarray,
    lower_90: np.ndarray,
    upper_90: np.ndarray,
    mase_scale_24_mw: float,
) -> list[dict[str, Any]]:
    """Return per-horizon MAE, RMSE, MASE, baseline MAE, and 90% interval coverage."""
    rows: list[dict[str, Any]] = []
    for h in sorted({int(v) for v in horizons.tolist()}):
        mask = horizons == h
        yt = y_true[mask]
        yp = y_pred[mask]
        ya = anchor_day[mask]
        l90 = lower_90[mask]
        u90 = upper_90[mask]
        mae = float(np.abs(yp - yt).mean())
        rmse = float(np.sqrt(((yp - yt) ** 2).mean()))
        b_mae = float(np.abs(ya - yt).mean())
        cov90 = float(((yt >= l90) & (yt <= u90)).mean())
        wid90 = float((u90 - l90).mean())
        rows.append(
            {
                "horizon_hours": h,
                "n_predictions": int(yt.size),
                "mae_mw": round(mae, 2),
                "rmse_mw": round(rmse, 2),
                "mase_24": round(mae / mase_scale_24_mw, 4),
                "seasonal_naive_24h_mae_mw": round(b_mae, 2),
                "interval_90_coverage": round(cov90, 4),
                "interval_90_mean_width_mw": round(wid90, 2),
            }
        )
    return rows


def _rolling_origin_pairs(
    series: HourlySeries,
    target_start_utc: datetime,
    target_end_utc: datetime,
    *,
    horizon_hours: int = DEFAULT_HORIZON_HOURS,
    origin_step_hours: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate non-overlapping rolling-origin (origin_idx, horizon) pairs inside target range."""
    t_start_idx = max(0, int((target_start_utc - series.start_utc).total_seconds() // 3600))
    t_end_idx = min(
        len(series) - 1, int((target_end_utc - series.start_utc).total_seconds() // 3600)
    )

    origins: list[int] = []
    horizons: list[int] = []
    # Origin is strictly 1 hour before the start of each horizon window
    first_origin = t_start_idx - 1
    current_origin = first_origin
    while current_origin + 1 <= t_end_idx:
        for h in range(1, horizon_hours + 1):
            t_idx = current_origin + h
            if t_start_idx <= t_idx <= t_end_idx:
                origins.append(current_origin)
                horizons.append(h)
        current_origin += origin_step_hours
    return np.array(origins, dtype=np.int64), np.array(horizons, dtype=np.int64)


def _training_pairs(
    series: HourlySeries,
    train_start_utc: datetime,
    train_end_utc: datetime,
    *,
    primary_horizon: int = DEFAULT_HORIZON_HOURS,
    max_horizon: int = MAX_HORIZON_HOURS,
    primary_stride: int = 1,
    extended_stride: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate strictly in-sample training (origin_idx, horizon) pairs.

    Every target timestamp lies inside [train_start_utc, train_end_utc].
    """
    t_start_idx = max(0, int((train_start_utc - series.start_utc).total_seconds() // 3600))
    t_end_idx = min(
        len(series) - 1, int((train_end_utc - series.start_utc).total_seconds() // 3600)
    )

    origin_chunks: list[np.ndarray] = []
    horizon_chunks: list[np.ndarray] = []

    # Horizons 1..primary_horizon at full stride
    for h in range(1, primary_horizon + 1):
        valid_o = np.arange(
            max(0, t_start_idx - h), t_end_idx - h + 1, primary_stride, dtype=np.int64
        )
        if valid_o.size > 0:
            origin_chunks.append(valid_o)
            horizon_chunks.append(np.full(valid_o.size, h, dtype=np.int64))

    # Extended horizons primary_horizon+1..max_horizon at extended stride
    for h in range(primary_horizon + 1, max_horizon + 1):
        valid_o = np.arange(
            max(0, t_start_idx - h), t_end_idx - h + 1, extended_stride, dtype=np.int64
        )
        if valid_o.size > 0:
            origin_chunks.append(valid_o)
            horizon_chunks.append(np.full(valid_o.size, h, dtype=np.int64))

    return np.concatenate(origin_chunks), np.concatenate(horizon_chunks)


def calibrate_residual_intervals(
    horizons: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute signed empirical residual quantiles per horizon strictly from validation set.

    Interval at prediction y_hat for horizon h is [y_hat + q_low, y_hat + q_high],
    where residual = y_true - y_pred.
    """
    residuals = y_true - y_pred
    overall = {
        "q05": float(np.quantile(residuals, 0.05)),
        "q10": float(np.quantile(residuals, 0.10)),
        "q90": float(np.quantile(residuals, 0.90)),
        "q95": float(np.quantile(residuals, 0.95)),
        "n": int(residuals.size),
    }
    by_horizon: dict[str, dict[str, float]] = {}
    for h in sorted({int(v) for v in horizons.tolist()}):
        res_h = residuals[horizons == h]
        if res_h.size < 30:
            by_horizon[str(h)] = dict(overall)
        else:
            by_horizon[str(h)] = {
                "q05": float(np.quantile(res_h, 0.05)),
                "q10": float(np.quantile(res_h, 0.10)),
                "q90": float(np.quantile(res_h, 0.90)),
                "q95": float(np.quantile(res_h, 0.95)),
                "n": int(res_h.size),
            }
    return {"overall": overall, "by_horizon": by_horizon}  # type: ignore[return-value]


def apply_intervals(
    y_pred: np.ndarray,
    horizons: np.ndarray,
    quantiles: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply validation-calibrated residual quantile intervals to point predictions."""
    overall = quantiles["overall"]
    by_h = quantiles["by_horizon"]
    n = y_pred.shape[0]
    l80 = np.empty(n, dtype=np.float64)
    u80 = np.empty(n, dtype=np.float64)
    l90 = np.empty(n, dtype=np.float64)
    u90 = np.empty(n, dtype=np.float64)
    for i in range(n):
        q = by_h.get(str(int(horizons[i])), overall)
        l80[i] = y_pred[i] + float(q["q10"])
        u80[i] = y_pred[i] + float(q["q90"])
        l90[i] = y_pred[i] + float(q["q05"])
        u90[i] = y_pred[i] + float(q["q95"])
    return l80, u80, l90, u90


def _fit_sklearn_hgb(
    x_train: np.ndarray,
    y_train_resid: np.ndarray,
    *,
    random_state: int = 42,
) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=350,
        max_depth=8,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=random_state,
    )
    model.fit(x_train, y_train_resid)
    return model


def _fit_xgboost(
    x_train: np.ndarray,
    y_train_resid: np.ndarray,
    x_val: np.ndarray,
    y_val_resid: np.ndarray,
    *,
    random_state: int = 42,
) -> Any:
    if not XGBOOST_AVAILABLE or xgb is None:
        raise RuntimeError(f"XGBoost unavailable: {XGBOOST_IMPORT_ERROR}")
    model = xgb.XGBRegressor(
        n_estimators=600,
        learning_rate=0.04,
        max_depth=6,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        reg_alpha=0.1,
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
        early_stopping_rounds=30,
        eval_metric="mae",
    )
    model.fit(
        x_train,
        y_train_resid,
        eval_set=[(x_val, y_val_resid)],
        verbose=False,
    )
    return model


def train_and_evaluate(
    series: HourlySeries,
    split: SplitConfig | None = None,
    *,
    random_state: int = 42,
    horizon_hours: int = DEFAULT_HORIZON_HOURS,
    max_horizon_hours: int = MAX_HORIZON_HOURS,
    primary_stride: int = 1,
    extended_stride: int = 2,
) -> tuple[dict[str, Any], dict[str, Any], pl.DataFrame]:
    """Train baselines and gradient-boosted residual candidates, calibrate intervals on
    validation, and run strictly held-out rolling-origin evaluation on test.

    Returns:
        model_bundle: serializable artifact dictionary for FastAPI inference
        metrics_report: full reconciliation report across train/val/test and all models
        backtest_df: row-level held-out test predictions (exact reconciliation table)
    """
    split = split or SplitConfig()
    train_start = _parse_iso_naive_utc(split.train_start)
    train_end = _parse_iso_naive_utc(split.train_end)
    val_start = _parse_iso_naive_utc(split.val_start)
    val_end = _parse_iso_naive_utc(split.val_end)
    test_start = _parse_iso_naive_utc(split.test_start)
    test_end = _parse_iso_naive_utc(split.test_end)

    if not (train_start < train_end < val_start < val_end < test_start < test_end):
        raise ValueError("Split boundaries must be strictly chronological and non-overlapping")

    origin_table = precompute_origin_table(series)
    scales = compute_mase_denominators(series, train_start, train_end)
    mase_24 = scales["mase_scale_24_mw"]
    mase_168 = scales["mase_scale_168_mw"]
    train_mean = scales["train_mean_mw"]

    # Build train pairs (target strictly inside train window)
    tr_o, tr_h = _training_pairs(
        series,
        train_start,
        train_end,
        primary_horizon=horizon_hours,
        max_horizon=max_horizon_hours,
        primary_stride=primary_stride,
        extended_stride=extended_stride,
    )
    x_train, y_train, a_day_tr, _, _, tr_excl = build_feature_matrix(
        series, origin_table, tr_o, tr_h, require_target=True
    )
    y_train_resid = y_train - a_day_tr

    # Build validation rolling-origin 24h evaluation pairs (used for model selection)
    val_o, val_h = _rolling_origin_pairs(
        series, val_start, val_end, horizon_hours=horizon_hours, origin_step_hours=24
    )
    x_val, y_val, a_day_val, a_week_val, val_mask, val_excl = build_feature_matrix(
        series, origin_table, val_o, val_h, require_target=True
    )
    val_o_valid = val_o[val_mask]
    val_h_valid = val_h[val_mask]
    y_val_resid = y_val - a_day_val

    # Extended validation pairs (h=25..48) solely for interval calibration on long horizons
    val_ext_o, val_ext_h = _rolling_origin_pairs(
        series, val_start, val_end, horizon_hours=max_horizon_hours, origin_step_hours=24
    )
    x_val_ext, y_val_ext, a_day_val_ext, _, val_ext_mask, val_ext_excl = build_feature_matrix(
        series, origin_table, val_ext_o, val_ext_h, require_target=True
    )
    val_ext_h_valid = val_ext_h[val_ext_mask]

    # Build strictly held-out test rolling-origin 24h pairs (non-overlapping daily origins)
    te_o, te_h = _rolling_origin_pairs(
        series, test_start, test_end, horizon_hours=horizon_hours, origin_step_hours=24
    )
    x_test, y_test, a_day_test, a_week_test, te_mask, te_excl = build_feature_matrix(
        series, origin_table, te_o, te_h, require_target=True
    )
    te_o_valid = te_o[te_mask]
    te_h_valid = te_h[te_mask]

    # Fit candidate models (residual over origin-safe seasonal_naive_24h anchor)
    candidates: dict[str, Any] = {}
    val_preds: dict[str, np.ndarray] = {
        MODEL_TRAINING_MEAN: np.full(y_val.shape, train_mean, dtype=np.float64),
        MODEL_SEASONAL_NAIVE_24: a_day_val,
        MODEL_SEASONAL_NAIVE_168: a_week_val,
    }
    test_preds: dict[str, np.ndarray] = {
        MODEL_TRAINING_MEAN: np.full(y_test.shape, train_mean, dtype=np.float64),
        MODEL_SEASONAL_NAIVE_24: a_day_test,
        MODEL_SEASONAL_NAIVE_168: a_week_test,
    }

    hgb_model = _fit_sklearn_hgb(x_train, y_train_resid, random_state=random_state)
    candidates[MODEL_SKLEARN_HGB] = hgb_model
    val_preds[MODEL_SKLEARN_HGB] = a_day_val + hgb_model.predict(x_val)
    test_preds[MODEL_SKLEARN_HGB] = a_day_test + hgb_model.predict(x_test)

    if XGBOOST_AVAILABLE:
        xgb_model = _fit_xgboost(
            x_train, y_train_resid, x_val, y_val_resid, random_state=random_state
        )
        candidates[MODEL_XGBOOST] = xgb_model
        val_preds[MODEL_XGBOOST] = a_day_val + xgb_model.predict(x_val)
        test_preds[MODEL_XGBOOST] = a_day_test + xgb_model.predict(x_test)

    # Select champion strictly by Validation MAE (never by Test MAE)
    candidate_names = (
        [MODEL_XGBOOST, MODEL_SKLEARN_HGB] if XGBOOST_AVAILABLE else [MODEL_SKLEARN_HGB]
    )
    val_maes = {name: float(np.abs(val_preds[name] - y_val).mean()) for name in candidate_names}
    selected_model_name = min(val_maes, key=val_maes.__getitem__)
    selected_model = candidates[selected_model_name]

    # Calibrate prediction intervals strictly on Validation residuals (h=1..48)
    val_ext_pred = a_day_val_ext + selected_model.predict(x_val_ext)
    interval_quantiles = calibrate_residual_intervals(val_ext_h_valid, y_val_ext, val_ext_pred)

    # Apply calibrated intervals to validation (in-sample calibration check) and test (out-of-time)
    val_l80, val_u80, val_l90, val_u90 = apply_intervals(
        val_preds[selected_model_name], val_h_valid, interval_quantiles
    )
    te_l80, te_u80, te_l90, te_u90 = apply_intervals(
        test_preds[selected_model_name], te_h_valid, interval_quantiles
    )

    val_metrics_by_model: dict[str, Any] = {}
    test_metrics_by_model: dict[str, Any] = {}
    for name in val_preds:
        is_selected = name == selected_model_name
        val_metrics_by_model[name] = compute_regression_metrics(
            y_val,
            val_preds[name],
            val_o_valid,
            val_h_valid,
            mase_scale_24_mw=mase_24,
            mase_scale_168_mw=mase_168,
            lower_80=val_l80 if is_selected else None,
            upper_80=val_u80 if is_selected else None,
            lower_90=val_l90 if is_selected else None,
            upper_90=val_u90 if is_selected else None,
        )
        test_metrics_by_model[name] = compute_regression_metrics(
            y_test,
            test_preds[name],
            te_o_valid,
            te_h_valid,
            mase_scale_24_mw=mase_24,
            mase_scale_168_mw=mase_168,
            lower_80=te_l80 if is_selected else None,
            upper_80=te_u80 if is_selected else None,
            lower_90=te_l90 if is_selected else None,
            upper_90=te_u90 if is_selected else None,
        )

    # Horizon-by-horizon breakdown on strictly held-out test period
    horizon_breakdown = compute_horizon_breakdown(
        te_h_valid,
        y_test,
        test_preds[selected_model_name],
        a_day_test,
        te_l90,
        te_u90,
        mase_24,
    )

    # Exact backtest reconciliation dataframe for the 2024 test period
    origin_ts_strs = [
        (series.start_utc + timedelta(hours=int(o))).replace(tzinfo=UTC).isoformat()
        for o in te_o_valid.tolist()
    ]
    target_ts_strs = [
        (series.start_utc + timedelta(hours=int(o + h))).replace(tzinfo=UTC).isoformat()
        for o, h in zip(te_o_valid.tolist(), te_h_valid.tolist(), strict=True)
    ]
    sel_pred = test_preds[selected_model_name]
    backtest_data: dict[str, Any] = {
        "origin_utc": origin_ts_strs,
        "target_utc": target_ts_strs,
        "horizon_hours": te_h_valid.astype(np.int32).tolist(),
        "actual_demand_mw": np.round(y_test, 2).tolist(),
        "pred_selected_mw": np.round(sel_pred, 2).tolist(),
        "selected_model": [selected_model_name] * int(y_test.size),
        "lower_80_mw": np.round(te_l80, 2).tolist(),
        "upper_80_mw": np.round(te_u80, 2).tolist(),
        "lower_90_mw": np.round(te_l90, 2).tolist(),
        "upper_90_mw": np.round(te_u90, 2).tolist(),
        "pred_training_mean_mw": np.round(test_preds[MODEL_TRAINING_MEAN], 2).tolist(),
        "pred_seasonal_naive_24h_mw": np.round(test_preds[MODEL_SEASONAL_NAIVE_24], 2).tolist(),
        "pred_seasonal_naive_168h_mw": np.round(test_preds[MODEL_SEASONAL_NAIVE_168], 2).tolist(),
        "pred_sklearn_hgb_residual_mw": np.round(test_preds[MODEL_SKLEARN_HGB], 2).tolist(),
        "abs_error_selected_mw": np.round(np.abs(sel_pred - y_test), 2).tolist(),
        "residual_selected_mw": np.round(y_test - sel_pred, 2).tolist(),
    }
    if MODEL_XGBOOST in test_preds:
        backtest_data["pred_xgboost_residual_mw"] = np.round(test_preds[MODEL_XGBOOST], 2).tolist()
    backtest_df = pl.DataFrame(backtest_data)

    # Also compute exact feature importances when available
    feature_importances: list[dict[str, Any]] = []
    if hasattr(selected_model, "feature_importances_"):
        raw_imp = selected_model.feature_importances_
        pairs = sorted(
            zip(FEATURE_COLUMNS, [float(v) for v in raw_imp], strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
        feature_importances = [
            {"feature": name, "importance": round(val, 5)} for name, val in pairs[:15]
        ]

    # Exact model version tag
    test_tag = f"{test_start.year}"
    model_version = f"{MODEL_VERSION_PREFIX}-{selected_model_name}-t{test_tag}"
    trained_at_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Test improvement vs seasonal-naive 24h & 168h
    sel_test_mae = test_metrics_by_model[selected_model_name]["mae_mw"]
    sn24_test_mae = test_metrics_by_model[MODEL_SEASONAL_NAIVE_24]["mae_mw"]
    sn168_test_mae = test_metrics_by_model[MODEL_SEASONAL_NAIVE_168]["mae_mw"]
    improvement_vs_sn24_pct = round((sn24_test_mae - sel_test_mae) / sn24_test_mae * 100.0, 2)
    improvement_vs_sn168_pct = round((sn168_test_mae - sel_test_mae) / sn168_test_mae * 100.0, 2)

    # Count distinct rolling origins evaluated on test
    unique_test_origins = int(np.unique(te_o_valid).size)
    expected_test_hours = int((test_end - test_start).total_seconds() // 3600) + 1
    coverage_pct = round(float(y_test.size) / expected_test_hours * 100.0, 2)

    metrics_report: dict[str, Any] = {
        "model_version": model_version,
        "selected_model": selected_model_name,
        "selection_criterion": "lowest rolling-origin 24h MAE on validation split (2023 UTC)",
        "target_formulation": "residual over origin-safe seasonal_naive_24h anchor",
        "trained_at_utc": trained_at_utc,
        "random_state": random_state,
        "unit": "MW",
        "xgboost_runtime": {
            "available": XGBOOST_AVAILABLE,
            "version": XGBOOST_VERSION,
            "import_error": XGBOOST_IMPORT_ERROR,
        },
        "feature_columns": list(FEATURE_COLUMNS),
        "splits": {
            "train": {"start_utc": split.train_start, "end_utc": split.train_end},
            "validation": {"start_utc": split.val_start, "end_utc": split.val_end},
            "test": {"start_utc": split.test_start, "end_utc": split.test_end},
        },
        "training_config": {
            "primary_horizon_hours": horizon_hours,
            "max_horizon_hours": max_horizon_hours,
            "primary_origin_stride_hours": primary_stride,
            "extended_origin_stride_hours": extended_stride,
        },
        "denominators": {
            "mase_scale_24_mw": round(mase_24, 4),
            "mase_scale_168_mw": round(mase_168, 4),
            "train_mean_mw": round(train_mean, 2),
            "train_valid_hours": scales["train_valid_count"],
            "mase_definition": (
                "MAE divided by in-sample mean absolute 24-hour (or 168-hour) naive difference "
                "computed strictly on valid adjacent pairs in the 2019-2022 training split."
            ),
        },
        "window_exclusions": {
            "train": tr_excl,
            "validation_24h": val_excl,
            "validation_48h_interval_calibration": val_ext_excl,
            "test_24h": te_excl,
        },
        "test_coverage": {
            "expected_test_utc_hours": expected_test_hours,
            "evaluated_test_predictions": int(y_test.size),
            "excluded_test_pairs": int(te_excl["total_candidate_pairs"] - te_excl["valid_pairs"]),
            "coverage_pct": coverage_pct,
            "distinct_rolling_origins": unique_test_origins,
            "origin_step_hours": 24,
            "horizon_hours": horizon_hours,
        },
        "comparison_summary_test": {
            "selected_vs_seasonal_naive_24h_mae_delta_mw": round(sel_test_mae - sn24_test_mae, 2),
            "selected_vs_seasonal_naive_24h_improvement_pct": improvement_vs_sn24_pct,
            "selected_vs_seasonal_naive_168h_mae_delta_mw": round(sel_test_mae - sn168_test_mae, 2),
            "selected_vs_seasonal_naive_168h_improvement_pct": improvement_vs_sn168_pct,
        },
        "interval_method": {
            "name": "horizon-specific empirical residual quantiles",
            "calibration_split": "validation (2023 UTC rolling-origin residuals, h=1..48)",
            "formula": (
                "lower = pred + q_low(h), upper = pred + q_high(h) where residual = actual - pred"
            ),
            "nominal_levels": [0.80, 0.90],
        },
        "validation_metrics": val_metrics_by_model,
        "test_metrics": test_metrics_by_model,
        "test_horizon_breakdown": horizon_breakdown,
        "top_feature_importances": feature_importances,
    }

    model_bundle: dict[str, Any] = {
        "model_version": model_version,
        "selected_model_name": selected_model_name,
        "estimator": selected_model,
        "feature_columns": list(FEATURE_COLUMNS),
        "target_formulation": "residual_over_anchor_prev_day",
        "interval_quantiles": interval_quantiles,
        "train_mean_mw": train_mean,
        "mase_scale_24_mw": mase_24,
        "mase_scale_168_mw": mase_168,
        "trained_at_utc": trained_at_utc,
        "random_state": random_state,
        "max_horizon_hours": max_horizon_hours,
        "splits": metrics_report["splits"],
        "xgboost_available": XGBOOST_AVAILABLE,
    }
    if not math.isfinite(mase_24) or mase_24 <= 0:
        raise ValueError("Invalid MASE scale denominator computed from training split")
    return model_bundle, metrics_report, backtest_df
