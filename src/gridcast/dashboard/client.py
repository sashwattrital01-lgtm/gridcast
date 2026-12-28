"""Small, cached HTTP client for the GridCast dashboard."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import httpx
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"


class DashboardAPIError(RuntimeError):
    """An actionable error returned while the dashboard talks to its API."""


def api_base_url() -> str:
    """Return the configured API origin without a trailing slash."""
    return os.environ.get("GRIDCAST_API_URL", DEFAULT_API_URL).rstrip("/")


@st.cache_resource
def _http_client(base_url: str) -> httpx.Client:
    return httpx.Client(base_url=base_url, timeout=httpx.Timeout(15.0))


def _get_json(base_url: str, path: str) -> dict[str, Any]:
    try:
        response = _http_client(base_url).get(path)
    except httpx.RequestError as exc:
        raise DashboardAPIError(
            f"Cannot reach the GridCast API at {base_url}. Start the API with "
            "`uv run uvicorn gridcast.service.app:app --host 127.0.0.1 --port 8000` "
            "or set GRIDCAST_API_URL."
        ) from exc
    if not response.is_success:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise DashboardAPIError(f"GridCast API returned HTTP {response.status_code}: {detail}")
    try:
        body = response.json()
    except ValueError as exc:
        raise DashboardAPIError(f"GridCast API returned invalid JSON for {path}.") from exc
    if not isinstance(body, dict):
        raise DashboardAPIError(f"GridCast API returned an unexpected response for {path}.")
    return body


@st.cache_data(ttl="30s")
def get_health(base_url: str) -> dict[str, Any]:
    return _get_json(base_url, "/api/v1/health")


@st.cache_data(ttl="5m")
def get_catalog(base_url: str) -> dict[str, Any]:
    return _get_json(base_url, "/api/v1/catalog")


@st.cache_data(ttl="5m")
def get_metrics(base_url: str) -> dict[str, Any]:
    return _get_json(base_url, "/api/v1/metrics")


@st.cache_data(ttl="5m")
def get_quality(base_url: str) -> dict[str, Any]:
    return _get_json(base_url, "/api/v1/quality")


def run_forecast(base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        response = _http_client(base_url).post("/api/v1/forecast", json=payload)
    except httpx.RequestError as exc:
        raise DashboardAPIError(f"Forecast request could not reach {base_url}.") from exc
    if not response.is_success:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise DashboardAPIError(f"Forecast rejected (HTTP {response.status_code}): {detail}")
    try:
        body = response.json()
    except ValueError as exc:
        raise DashboardAPIError("Forecast API returned invalid JSON.") from exc
    if not isinstance(body, dict):
        raise DashboardAPIError("Forecast API returned an unexpected response.")
    return body


@st.cache_data(ttl="30m")
def get_run_csv(base_url: str, run_id: str) -> bytes:
    path = f"/api/v1/exports/{quote(run_id, safe='')}.csv"
    try:
        response = _http_client(base_url).get(path)
    except httpx.RequestError as exc:
        raise DashboardAPIError("Could not retrieve the CSV for this forecast run.") from exc
    if not response.is_success:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise DashboardAPIError(f"CSV export unavailable (HTTP {response.status_code}): {detail}")
    return response.content
