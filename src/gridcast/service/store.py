"""Artifact store, integrity checker, deterministic run engine, and CSV exporter."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import OrderedDict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl

from gridcast.analytics.features import (
    FEATURE_COLUMNS,
    MIN_ORIGIN_HISTORY_HOURS,
    HourlySeries,
    build_forecast_features_for_origin,
    build_hourly_series,
    precompute_origin_table,
)
from gridcast.analytics.modeling import apply_intervals
from gridcast.config import (
    ARTIFACT_CHECKSUMS_JSON,
    ARTIFACTS_DIR,
    DEFAULT_HORIZON_HOURS,
    DEFAULT_UNIT,
    MAX_HORIZON_HOURS,
    METRICS_JSON,
    MIN_HORIZON_HOURS,
    MODEL_JOBLIB,
    OBSERVATIONS_PARQUET,
    SOURCE_MANIFEST_JSON,
    SUPPORTED_REGIONS,
)
from gridcast.ingestion.eia930 import sha256_file
from gridcast.service.schemas import (
    CatalogResponse,
    DateRange,
    ExcludedForecastStep,
    ForecastNormalizedInputs,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    HistoryPoint,
    SourceCitation,
)

MAX_CACHED_RUNS = 256

CSV_EXPORT_COLUMNS = (
    "run_id",
    "region",
    "model_version",
    "selected_model",
    "origin_utc",
    "target_utc",
    "horizon_hours",
    "unit",
    "forecast_mw",
    "lower_80_mw",
    "upper_80_mw",
    "lower_90_mw",
    "upper_90_mw",
    "seasonal_naive_24h_mw",
    "seasonal_naive_168h_mw",
    "scenario_shock_pct",
    "scenario_forecast_mw",
    "peak_threshold_mw",
    "exceeds_threshold",
    "baseline_exceeds_threshold",
    "is_peak_hour",
    "actual_demand_mw",
)


class ArtifactNotReadyError(RuntimeError):
    """Raised when required artifacts are missing, corrupted, or schema-mismatched."""


class RunNotFoundError(KeyError):
    """Raised when requesting CSV export for an unknown run ID."""


def compute_run_id(
    normalized_inputs: dict[str, Any],
    *,
    model_version: str,
    source_index_sha256: str,
) -> str:
    """Deterministic run identifier derived from canonical inputs, model, and source digest."""
    payload = {
        "inputs": normalized_inputs,
        "model_version": model_version,
        "source_index_sha256": source_index_sha256,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"gc-{hashlib.sha256(canonical).hexdigest()[:16]}"


class GridCastStore:
    """In-memory read-only serving store backed by verified versioned artifacts."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.ready: bool = False
        self.artifact_integrity: str = "missing"
        self.issues: list[str] = []

        self.observations_df: pl.DataFrame | None = None
        self.series: HourlySeries | None = None
        self.origin_table: dict[str, np.ndarray] | None = None
        self.exclusion_by_ts: dict[datetime, str | None] = {}
        self.source_manifest: dict[str, Any] | None = None
        self.metrics: dict[str, Any] | None = None
        self.model_bundle: dict[str, Any] | None = None
        self.checksums: dict[str, Any] | None = None
        self._runs: OrderedDict[str, ForecastResponse] = OrderedDict()

        self.reload()

    def reload(self) -> None:
        """Load and integrity-verify all artifacts from disk."""
        self.ready = False
        self.issues = []
        self._runs.clear()

        required_paths = [
            self.artifacts_dir / OBSERVATIONS_PARQUET,
            self.artifacts_dir / SOURCE_MANIFEST_JSON,
            self.artifacts_dir / MODEL_JOBLIB,
            self.artifacts_dir / METRICS_JSON,
            self.artifacts_dir / ARTIFACT_CHECKSUMS_JSON,
        ]
        missing = [p.name for p in required_paths if not p.exists()]
        if missing:
            self.artifact_integrity = "missing"
            self.issues.append(f"Missing required artifact files: {missing}")
            return

        try:
            checksums = json.loads(
                (self.artifacts_dir / ARTIFACT_CHECKSUMS_JSON).read_text(encoding="utf-8")
            )
            artifacts_meta = checksums.get("artifacts", {})
            for fname, meta in artifacts_meta.items():
                fpath = self.artifacts_dir / fname
                if not fpath.exists():
                    self.artifact_integrity = "missing"
                    self.issues.append(f"Checksum manifest references missing file: {fname}")
                    return
                actual_sha = sha256_file(fpath)
                if actual_sha != meta.get("sha256"):
                    self.artifact_integrity = "mismatch"
                    self.issues.append(f"SHA-256 mismatch for artifact {fname}")
                    return

            source_manifest = json.loads(
                (self.artifacts_dir / SOURCE_MANIFEST_JSON).read_text(encoding="utf-8")
            )
            metrics = json.loads((self.artifacts_dir / METRICS_JSON).read_text(encoding="utf-8"))
            model_bundle = joblib.load(self.artifacts_dir / MODEL_JOBLIB)
            observations_df = pl.read_parquet(self.artifacts_dir / OBSERVATIONS_PARQUET)

            if list(model_bundle.get("feature_columns", [])) != list(FEATURE_COLUMNS):
                self.artifact_integrity = "mismatch"
                self.issues.append("Serialized model feature schema does not match runtime code")
                return
            if model_bundle.get("model_version") != metrics.get("model_version"):
                self.artifact_integrity = "mismatch"
                self.issues.append("model_version mismatch between model_bundle and metrics.json")
                return
            if model_bundle.get("source_index_sha256") != source_manifest.get("index_sha256"):
                self.artifact_integrity = "mismatch"
                self.issues.append("source_index_sha256 mismatch between model and source_manifest")
                return

            series = build_hourly_series(observations_df)
            origin_table = precompute_origin_table(series)
            excl_map = {
                row["utc_time_end_of_hour"]: row["exclusion_reason"]
                for row in observations_df.select(
                    ["utc_time_end_of_hour", "exclusion_reason"]
                ).to_dicts()
            }

            self.checksums = checksums
            self.source_manifest = source_manifest
            self.metrics = metrics
            self.model_bundle = model_bundle
            self.observations_df = observations_df
            self.series = series
            self.origin_table = origin_table
            self.exclusion_by_ts = excl_map
            self.artifact_integrity = "verified"
            self.ready = True
        except Exception as exc:
            self.artifact_integrity = "mismatch"
            self.issues.append(f"Failed loading artifacts: {exc}")

    def _ensure_ready(self) -> None:
        if not self.ready:
            detail = "; ".join(self.issues) or "Artifacts are not ready"
            raise ArtifactNotReadyError(detail)

    def _freshness(self) -> str:
        if not self.ready:
            return "missing"
        # Local static snapshot vintage is always surfaced explicitly
        return "verified_local_cache"

    def health(self) -> HealthResponse:
        if not self.ready:
            return HealthResponse(
                status="unavailable",
                ready=False,
                freshness="missing" if self.artifact_integrity == "missing" else "stale_cache",
                artifact_integrity=self.artifact_integrity,  # type: ignore[arg-type]
                issues=self.issues,
            )
        assert self.source_manifest is not None and self.model_bundle is not None
        return HealthResponse(
            status="ok",
            ready=True,
            freshness="verified_local_cache",
            region=self.source_manifest["region"],
            model_version=self.model_bundle["model_version"],
            selected_model=self.model_bundle["selected_model_name"],
            source_downloaded_at_utc=self.source_manifest["downloaded_at_utc"],
            source_validated_at_utc=self.source_manifest["validated_at_utc"],
            source_file_count=int(self.source_manifest["file_count"]),
            artifact_integrity="verified",
            issues=[],
        )

    def catalog(self) -> CatalogResponse:
        self._ensure_ready()
        assert (
            self.source_manifest is not None
            and self.metrics is not None
            and self.model_bundle is not None
            and self.series is not None
        )
        min_origin = (
            (self.series.start_utc + timedelta(hours=MIN_ORIGIN_HISTORY_HOURS))
            .replace(tzinfo=UTC)
            .isoformat()
        )
        max_origin = self.series.end_utc.replace(tzinfo=UTC).isoformat()
        # Default origin: 24 hours before the end of the 2024 UTC test period
        default_dt = datetime(2024, 12, 30, 23, 0, 0)
        if default_dt not in self.series.ts_to_idx:
            default_dt = self.series.end_utc - timedelta(hours=24)
        default_origin = default_dt.replace(tzinfo=UTC).isoformat()

        splits_raw = self.metrics["splits"]
        return CatalogResponse(
            region=self.source_manifest["region"],
            supported_regions=list(SUPPORTED_REGIONS),
            unit=DEFAULT_UNIT,
            time_basis=self.source_manifest["time_basis"],
            available_range=DateRange(
                start_utc=self.series.start_utc.replace(tzinfo=UTC).isoformat(),
                end_utc=max_origin,
            ),
            min_forecast_origin_utc=min_origin,
            max_forecast_origin_utc=max_origin,
            default_origin_utc=default_origin,
            default_horizon_hours=DEFAULT_HORIZON_HOURS,
            min_horizon_hours=MIN_HORIZON_HOURS,
            max_horizon_hours=MAX_HORIZON_HOURS,
            evaluation_splits={
                name: DateRange(start_utc=vals["start_utc"], end_utc=vals["end_utc"])
                for name, vals in splits_raw.items()
            },
            model_version=self.model_bundle["model_version"],
            selected_model=self.model_bundle["selected_model_name"],
            trained_at_utc=self.model_bundle["trained_at_utc"],
            valid_observation_count=int(self.source_manifest["quality"]["valid_rows"]),
            excluded_observation_count=int(self.source_manifest["quality"]["total_excluded_rows"]),
            domain_bounds_mw=self.source_manifest["domain_bounds"],
            source=SourceCitation(
                acknowledgment=self.source_manifest["source_acknowledgment"],
                index_url=self.source_manifest["index_url"],
                index_sha256=self.source_manifest["index_sha256"],
                docs_url=self.source_manifest["docs_url"],
                reuse_policy_url=self.source_manifest["reuse_policy_url"],
                reuse_caveat=self.source_manifest["reuse_caveat"],
                downloaded_at_utc=self.source_manifest["downloaded_at_utc"],
                file_count=int(self.source_manifest["file_count"]),
            ),
        )

    def get_metrics(self) -> dict[str, Any]:
        self._ensure_ready()
        assert self.metrics is not None
        return self.metrics

    def get_quality(self) -> dict[str, Any]:
        self._ensure_ready()
        assert self.source_manifest is not None
        return {
            "region": self.source_manifest["region"],
            "unit": self.source_manifest["unit"],
            "time_basis": self.source_manifest["time_basis"],
            "domain_bounds_mw": self.source_manifest["domain_bounds"],
            "quality_summary": self.source_manifest["quality"],
            "source_files": self.source_manifest["files"],
        }

    def generate_forecast(self, req: ForecastRequest) -> ForecastResponse:
        self._ensure_ready()
        assert (
            self.series is not None
            and self.origin_table is not None
            and self.model_bundle is not None
            and self.source_manifest is not None
        )

        if req.region not in SUPPORTED_REGIONS:
            raise ValueError(
                f"Unsupported region {req.region!r}. Supported regions: {list(SUPPORTED_REGIONS)}"
            )

        origin_dt = datetime.fromisoformat(req.origin).astimezone(UTC).replace(tzinfo=None)
        min_allowed_origin = self.series.start_utc + timedelta(hours=MIN_ORIGIN_HISTORY_HOURS)
        max_allowed_origin = self.series.end_utc
        if origin_dt < min_allowed_origin or origin_dt > max_allowed_origin:
            raise ValueError(
                f"origin {req.origin} is outside supported forecast origin range "
                f"[{min_allowed_origin.replace(tzinfo=UTC).isoformat()}, "
                f"{max_allowed_origin.replace(tzinfo=UTC).isoformat()}]"
            )

        scenario_label = (
            "baseline_model_forecast"
            if req.shock_pct == 0.0
            else f"scenario_assumption_shock_{req.shock_pct:+.1f}pct"
        )
        normalized = ForecastNormalizedInputs(
            region=req.region,
            origin_utc=origin_dt.replace(tzinfo=UTC).isoformat(),
            horizon_hours=req.horizon_hours,
            history_hours=req.history_hours,
            peak_threshold_mw=req.peak_threshold_mw,
            shock_pct=req.shock_pct,
            scenario_label=scenario_label,
        )
        run_id = compute_run_id(
            normalized.model_dump(),
            model_version=self.model_bundle["model_version"],
            source_index_sha256=self.source_manifest["index_sha256"],
        )

        # Trailing observed history strictly <= origin_dt
        origin_idx = self.series.ts_to_idx[origin_dt]
        hist_start = max(0, origin_idx - req.history_hours + 1)
        history_points: list[HistoryPoint] = []
        for idx in range(hist_start, origin_idx + 1):
            ts = self.series.start_utc + timedelta(hours=idx)
            val = self.series.demand[idx]
            is_valid = bool(np.isfinite(val))
            history_points.append(
                HistoryPoint(
                    utc_time_end_of_hour=ts.replace(tzinfo=UTC).isoformat(),
                    demand_mw=round(float(val), 2) if is_valid else None,
                    is_valid_observation=is_valid,
                    exclusion_reason=self.exclusion_by_ts.get(ts),
                )
            )

        x_mat, valid_h, y_actual, a_day, a_week, excluded_raw = build_forecast_features_for_origin(
            self.series, self.origin_table, origin_dt, req.horizon_hours
        )
        excluded_steps = [
            ExcludedForecastStep(
                horizon_hours=int(e["horizon_hours"]),
                target_utc=datetime.fromisoformat(e["target_utc"]).replace(tzinfo=UTC).isoformat(),
                reason=e["reason"],
            )
            for e in excluded_raw
        ]

        forecast_points: list[ForecastPoint] = []
        peak_summary: dict[str, Any] = {
            "peak_forecast_mw": None,
            "peak_scenario_mw": None,
            "peak_target_utc": None,
            "peak_threshold_mw": req.peak_threshold_mw,
            "threshold_exceedance_hours": 0,
            "baseline_threshold_exceedance_hours": 0,
        }

        if valid_h.size == 0:
            status = "insufficient_valid_observations"
            empty_reason = (
                "No qualifying forecast points: origin demand or required seasonal anchor lags "
                "are missing/excluded (no interpolation is performed)."
            )
        else:
            estimator = self.model_bundle["estimator"]
            pred_resid = np.asarray(estimator.predict(x_mat), dtype=np.float64)
            y_pred = a_day + pred_resid
            l80, u80, l90, u90 = apply_intervals(
                y_pred, valid_h, self.model_bundle["interval_quantiles"]
            )
            mult = 1.0 + (req.shock_pct / 100.0)
            scenario_vals = y_pred * mult
            peak_pos = int(np.argmax(scenario_vals))

            exc_count = 0
            base_exc_count = 0
            for i in range(valid_h.size):
                h = int(valid_h[i])
                target_ts = (origin_dt + timedelta(hours=h)).replace(tzinfo=UTC).isoformat()
                f_mw = round(float(y_pred[i]), 2)
                s_mw = round(float(scenario_vals[i]), 2)
                exc_flag: bool | None = None
                base_exc_flag: bool | None = None
                if req.peak_threshold_mw is not None:
                    exc_flag = bool(s_mw >= req.peak_threshold_mw)
                    base_exc_flag = bool(f_mw >= req.peak_threshold_mw)
                    if exc_flag:
                        exc_count += 1
                    if base_exc_flag:
                        base_exc_count += 1
                actual_val = float(y_actual[i])
                forecast_points.append(
                    ForecastPoint(
                        horizon_hours=h,
                        target_utc=target_ts,
                        forecast_mw=f_mw,
                        lower_80_mw=round(float(l80[i]), 2),
                        upper_80_mw=round(float(u80[i]), 2),
                        lower_90_mw=round(float(l90[i]), 2),
                        upper_90_mw=round(float(u90[i]), 2),
                        seasonal_naive_24h_mw=round(float(a_day[i]), 2),
                        seasonal_naive_168h_mw=round(float(a_week[i]), 2),
                        scenario_forecast_mw=s_mw,
                        exceeds_threshold=exc_flag,
                        baseline_exceeds_threshold=base_exc_flag,
                        is_peak_hour=(i == peak_pos),
                        actual_demand_mw=round(actual_val, 2) if np.isfinite(actual_val) else None,
                    )
                )

            peak_summary = {
                "peak_forecast_mw": round(float(y_pred[peak_pos]), 2),
                "peak_scenario_mw": forecast_points[peak_pos].scenario_forecast_mw,
                "peak_target_utc": forecast_points[peak_pos].target_utc,
                "peak_threshold_mw": req.peak_threshold_mw,
                "threshold_exceedance_hours": exc_count,
                "baseline_threshold_exceedance_hours": base_exc_count,
            }
            if excluded_steps:
                status = "partial"
                empty_reason = None
            else:
                status = "ok"
                empty_reason = None

        response = ForecastResponse(
            run_id=run_id,
            status=status,  # type: ignore[arg-type]
            empty_reason=empty_reason,
            region=req.region,
            unit=DEFAULT_UNIT,
            model_version=self.model_bundle["model_version"],
            selected_model=self.model_bundle["selected_model_name"],
            source_index_sha256=self.source_manifest["index_sha256"],
            source_downloaded_at_utc=self.source_manifest["downloaded_at_utc"],
            freshness=self._freshness(),
            normalized_inputs=normalized,
            observed_history=history_points,
            forecast=forecast_points,
            excluded_steps=excluded_steps,
            peak_summary=peak_summary,
            export_csv_url=f"/api/v1/exports/{run_id}.csv",
        )

        # Bounded LRU cache for run-bound CSV exports
        self._runs[run_id] = response
        self._runs.move_to_end(run_id)
        while len(self._runs) > MAX_CACHED_RUNS:
            self._runs.popitem(last=False)
        return response

    def export_run_csv(self, run_id: str) -> str:
        """Render the exact forecast evidence rows for a cached run ID as CSV."""
        if run_id not in self._runs:
            raise RunNotFoundError(f"Unknown run_id: {run_id!r}")
        run = self._runs[run_id]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=CSV_EXPORT_COLUMNS)
        writer.writeheader()
        for pt in run.forecast:
            writer.writerow(
                {
                    "run_id": run.run_id,
                    "region": run.region,
                    "model_version": run.model_version,
                    "selected_model": run.selected_model,
                    "origin_utc": run.normalized_inputs.origin_utc,
                    "target_utc": pt.target_utc,
                    "horizon_hours": pt.horizon_hours,
                    "unit": run.unit,
                    "forecast_mw": pt.forecast_mw,
                    "lower_80_mw": pt.lower_80_mw,
                    "upper_80_mw": pt.upper_80_mw,
                    "lower_90_mw": pt.lower_90_mw,
                    "upper_90_mw": pt.upper_90_mw,
                    "seasonal_naive_24h_mw": pt.seasonal_naive_24h_mw,
                    "seasonal_naive_168h_mw": pt.seasonal_naive_168h_mw,
                    "scenario_shock_pct": run.normalized_inputs.shock_pct,
                    "scenario_forecast_mw": pt.scenario_forecast_mw,
                    "peak_threshold_mw": run.normalized_inputs.peak_threshold_mw,
                    "exceeds_threshold": pt.exceeds_threshold,
                    "baseline_exceeds_threshold": pt.baseline_exceeds_threshold,
                    "is_peak_hour": pt.is_peak_hour,
                    "actual_demand_mw": pt.actual_demand_mw,
                }
            )
        return buffer.getvalue()
