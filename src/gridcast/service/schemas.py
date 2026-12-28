"""Typed Pydantic request and response schemas for the GridCast FastAPI service."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from gridcast.config import (
    DEFAULT_HISTORY_HOURS,
    DEFAULT_HORIZON_HOURS,
    DEFAULT_REGION,
    MAX_HORIZON_HOURS,
    MIN_HORIZON_HOURS,
)


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded", "unavailable"]
    ready: bool
    freshness: Literal["verified_local_cache", "stale_cache", "missing"]
    region: str | None = None
    model_version: str | None = None
    selected_model: str | None = None
    source_downloaded_at_utc: str | None = None
    source_validated_at_utc: str | None = None
    source_file_count: int = 0
    artifact_integrity: Literal["verified", "mismatch", "missing"]
    issues: list[str] = Field(default_factory=list)


class SourceCitation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    acknowledgment: str
    index_url: str
    index_sha256: str
    docs_url: str
    reuse_policy_url: str
    reuse_caveat: str
    downloaded_at_utc: str
    file_count: int


class DateRange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_utc: str
    end_utc: str


class CatalogResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region: str
    supported_regions: list[str]
    unit: str
    time_basis: str
    available_range: DateRange
    min_forecast_origin_utc: str
    max_forecast_origin_utc: str
    default_origin_utc: str
    default_horizon_hours: int
    min_horizon_hours: int
    max_horizon_hours: int
    evaluation_splits: dict[str, DateRange]
    model_version: str
    selected_model: str
    trained_at_utc: str
    valid_observation_count: int
    excluded_observation_count: int
    domain_bounds_mw: dict[str, Any]
    source: SourceCitation


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region: str = Field(default=DEFAULT_REGION, description="Balancing authority code (PJM).")
    origin: str = Field(
        ...,
        description="Forecast origin timestamp in ISO-8601 UTC (e.g. '2024-07-15T00:00:00Z').",
    )
    horizon_hours: int = Field(
        default=DEFAULT_HORIZON_HOURS,
        ge=MIN_HORIZON_HOURS,
        le=MAX_HORIZON_HOURS,
        description="Number of consecutive hourly steps to forecast (1-48).",
    )
    history_hours: int = Field(
        default=DEFAULT_HISTORY_HOURS,
        ge=24,
        le=336,
        description="Trailing observed history window to return prior to origin (24-336).",
    )
    peak_threshold_mw: float | None = Field(
        default=None,
        gt=0,
        le=250_000,
        description="Optional user-selected operational MW threshold (scenario assumption).",
    )
    shock_pct: float = Field(
        default=0.0,
        ge=-30.0,
        le=30.0,
        description="Optional scenario demand multiplier % (not a model prediction).",
    )

    @field_validator("region")
    @classmethod
    def normalize_region(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("origin")
    @classmethod
    def validate_origin_iso(cls, v: str) -> str:
        text = v.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"origin must be a valid ISO-8601 UTC timestamp: {v!r}") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        else:
            dt = dt.astimezone(UTC)
        if dt.minute != 0 or dt.second != 0 or dt.microsecond != 0:
            raise ValueError("origin must align exactly to an hourly UTC boundary (MM:SS = 00:00)")
        return dt.isoformat()


class HistoryPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    utc_time_end_of_hour: str
    demand_mw: float | None
    is_valid_observation: bool
    exclusion_reason: str | None = None


class ForecastPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    horizon_hours: int
    target_utc: str
    forecast_mw: float
    lower_80_mw: float
    upper_80_mw: float
    lower_90_mw: float
    upper_90_mw: float
    seasonal_naive_24h_mw: float
    seasonal_naive_168h_mw: float
    scenario_forecast_mw: float
    exceeds_threshold: bool | None = None
    baseline_exceeds_threshold: bool | None = None
    is_peak_hour: bool
    actual_demand_mw: float | None = None


class ExcludedForecastStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    horizon_hours: int
    target_utc: str
    reason: str


class ForecastNormalizedInputs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region: str
    origin_utc: str
    horizon_hours: int
    history_hours: int
    peak_threshold_mw: float | None
    shock_pct: float
    scenario_label: str


class ForecastResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: Literal["ok", "partial", "insufficient_valid_observations"]
    empty_reason: str | None = None
    region: str
    unit: str
    model_version: str
    selected_model: str
    source_index_sha256: str
    source_downloaded_at_utc: str
    freshness: str
    normalized_inputs: ForecastNormalizedInputs
    observed_history: list[HistoryPoint]
    forecast: list[ForecastPoint]
    excluded_steps: list[ExcludedForecastStep]
    peak_summary: dict[str, Any]
    export_csv_url: str


class MetricsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_version: str
    selected_model: str
    selection_criterion: str
    target_formulation: str
    trained_at_utc: str
    random_state: int
    unit: str
    source_index_sha256: str
    source_downloaded_at_utc: str
    source_file_count: int
    xgboost_runtime: dict[str, Any]
    feature_columns: list[str]
    splits: dict[str, Any]
    training_config: dict[str, Any]
    denominators: dict[str, Any]
    window_exclusions: dict[str, Any]
    test_coverage: dict[str, Any]
    comparison_summary_test: dict[str, Any]
    interval_method: dict[str, Any]
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    test_horizon_breakdown: list[dict[str, Any]]
    top_feature_importances: list[dict[str, Any]]


class DataQualityResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    region: str
    unit: str
    time_basis: str
    domain_bounds_mw: dict[str, Any]
    quality_summary: dict[str, Any]
    source_files: list[dict[str, Any]]
