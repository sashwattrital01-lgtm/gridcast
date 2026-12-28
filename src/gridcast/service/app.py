"""FastAPI application implementing GridCast's typed analytical API."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from gridcast import __version__
from gridcast.config import ARTIFACTS_DIR
from gridcast.service.schemas import (
    CatalogResponse,
    DataQualityResponse,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    MetricsResponse,
)
from gridcast.service.store import ArtifactNotReadyError, GridCastStore, RunNotFoundError


def create_app(artifacts_dir: Path = ARTIFACTS_DIR) -> FastAPI:
    """Create a FastAPI app bound to the given versioned artifacts directory."""
    app = FastAPI(
        title="GridCast API",
        version=__version__,
        description=(
            "Hourly PJM regional load forecasting service built on official EIA Form 930 "
            "six-month bulk BALANCE CSVs."
        ),
    )
    store = GridCastStore(artifacts_dir=artifacts_dir)
    app.state.store = store

    @app.get("/api/v1/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        return store.health()

    @app.get("/api/v1/catalog", response_model=CatalogResponse)
    def get_catalog() -> CatalogResponse:
        try:
            return store.catalog()
        except ArtifactNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/v1/forecast", response_model=ForecastResponse)
    def post_forecast(request: ForecastRequest) -> ForecastResponse:
        try:
            return store.generate_forecast(request)
        except ArtifactNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"field_error": str(exc)},
            ) from exc

    @app.get("/api/v1/metrics", response_model=MetricsResponse)
    def get_metrics() -> MetricsResponse:
        try:
            return MetricsResponse(**store.get_metrics())
        except ArtifactNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/v1/quality", response_model=DataQualityResponse)
    def get_quality() -> DataQualityResponse:
        try:
            return DataQualityResponse(**store.get_quality())
        except ArtifactNotReadyError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/v1/exports/{run_id}.csv")
    def get_export_csv(run_id: str) -> PlainTextResponse:
        try:
            csv_body = store.export_run_csv(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Forecast run {run_id!r} not found. Run POST /api/v1/forecast first.",
            ) from exc
        return PlainTextResponse(
            content=csv_body,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="gridcast-{run_id}.csv"',
                "X-GridCast-Run-Id": run_id,
            },
        )

    return app


app = create_app()
