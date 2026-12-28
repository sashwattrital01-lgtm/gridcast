# GridCast

[![Verify GridCast](https://github.com/sashwattrital01-lgtm/gridcast/actions/workflows/ci.yml/badge.svg)](https://github.com/sashwattrital01-lgtm/gridcast/actions/workflows/ci.yml)

**How much should a planner trust tomorrow’s hourly load forecast?** On 8,642 held-out hours in 2024, GridCast reduced mean absolute error by **30.74%** against a forecast that repeats the prior day. The 90% interval covered just **84.9%** of outcomes. A lower average error still leaves meaningful peak risk.

![GridCast compares PJM observations, projected demand and yesterday’s load with empirical uncertainty bands](docs/load-desk.png)

Change an observation date, drag the forecast horizon or shift expected demand. The same API run drives the peak estimate, threshold hours, chart, hourly table, CSV and PDF. Use the model scorecard to compare five approaches. The data view traces excluded observations to EIA files.

> **Scope:** Educational and analytical decision support only. This is not a live grid feed, an operational alert, or a dispatch/control system.

## What it answers

- How does a next-24-hour PJM load model compare with 24-hour and 168-hour seasonal-naive forecasts?
- Where are forecast peaks, and how wide are the empirical prediction ranges?
- Which data windows were excluded for missing or implausible source observations?
- How would a user-specified threshold or uniform load-shift scenario change the displayed outlook?

## Architecture

```mermaid
flowchart LR
  E[EIA Form 930 index and BALANCE CSVs] --> I[Verified local cache and source manifest]
  I --> Q[UTC validation, DST audit, exclusions]
  Q --> A[EDA and leakage-safe features]
  A --> M[Baselines and fitted residual models]
  M --> V[Chronological validation and 2024 rolling-origin test]
  V --> R[Versioned model and metrics artifacts]
  R --> F[FastAPI service]
  F --> S[Streamlit load desk]
  F --> X[Run-bound CSV]
  S --> P[Run-bound PDF brief]
```

The Streamlit app is a client of the FastAPI contract: it does not embed forecast or metric values. `GET /api/v1/health`, `/catalog`, `/metrics`, and `/quality` supply readiness, source facts, evaluation results, and exclusions; `POST /api/v1/forecast` creates a run; `/exports/{run_id}.csv` returns its matching rows.

## Data and provenance

- **Primary source:** [U.S. EIA Form 930 Grid Monitor](https://www.eia.gov/electricity/gridmonitor/about), six-month BALANCE CSVs indexed by the [official EIA file index](https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_File_List_Meta.csv).
- **Region / unit / time:** PJM balancing authority (EIA region MIDA), megawatts, UTC end-of-hour sequence.
- **Coverage** spans 12 source files from January 2019 through December 2024 and 52,608 PJM rows. The [source manifest](artifacts/source_manifest.json) records the December 27, 2026 revisions retrieved December 28. The archive captures revised values, so replay cannot establish what was published at each historical origin.
- **Audit:** 52,457 valid load values; 142 missing demand records and 9 out-of-domain anomalies are excluded without interpolation or target backfill. UTC timestamps are unique and uninterrupted; six repeated local fall-back times remain distinct on UTC.
- **Raw cache:** the original bulk CSVs and intake manifest belong under ignored `data/raw/`. They are intentionally not distributed or committed; obtain the source from EIA or use an authorized, checksum-verified local cache.
- **Reuse:** attribute EIA when reusing outputs and review its [copyright and reuse policy](https://www.eia.gov/about/copyrights_reuse.php). EIA notes that third-party material can have separate terms; confirm any series-level exception before republishing derived results. Do not substitute restricted PJM Data Miner records.

The dashboard links the source documentation, reuse policy, index, revisions, checksums, and row-level exclusion diagnostics from the API.

## Method

### Quality and feature rules

`Demand (MW)` must be positive and no greater than the documented 200,000 MW PJM domain bound. A cluster-aware consistency check compares observations with EIA's published forecast and centered 13-hour rolling median; the nine flagged raw records remain visible as source diagnostics but are null in the model series. No EIA forecast, interpolation, or adjusted/imputed column is substituted for a target. Origin and target windows touching invalid observations are explicitly omitted.

Features use only calendar values and observations available at the forecast origin. Seasonal anchor indices are constrained to be no later than the origin for each requested horizon. A future-perturbation regression test checks that held-out future values cannot alter origin features.

### Modeling and evaluation

The selected model is an XGBoost residual regressor over the 24-hour seasonal-naive anchor:

`forecast(t + h | t) = seasonal_naive_24h(t + h | t) + XGBoost(features available at t, h)`

Training candidates also include a scikit-learn histogram gradient-boosted residual model. Baselines include the training mean and 24-hour / 168-hour seasonal naive. Model selection and horizon-specific empirical residual-quantile calibration use 2023 validation data; the model is evaluated on 2024 with daily rolling origins, one- to 24-hour targets, and strict window exclusion. MASE scales are computed on training observations only.

### Held-out results

| Model | 2024 MAE (MW) | RMSE (MW) | MAPE | MASE (24 h) |
|---|---:|---:|---:|---:|
| Training mean | 11,827.95 | 15,692.75 | 12.341% | 2.4059 |
| 168-hour seasonal naive | 8,903.44 | 12,130.71 | 9.265% | 1.8110 |
| 24-hour seasonal naive | 4,674.29 | 6,275.99 | 4.960% | 0.9508 |
| Scikit-learn HGB residual | 3,422.75 | 4,770.17 | 3.562% | 0.6962 |
| **XGBoost residual (selected)** | **3,237.27** | **4,488.20** | **3.399%** | **0.6585** |

The API also supports hours 25–48 using extended training and calibration. The table only evaluates hours 1–24. The [hourly prediction ledger](artifacts/backtest_predictions.csv) allows recalculation of the summary with mean absolute error equal to the sum of absolute forecast errors divided by the number of valid pairs.

The selected candidate's test MAE is 30.74% below the 24-hour naive baseline across 8,642 valid pairs (98.38% of 8,784 candidate pairs). This is one chronological year and one region, not evidence of performance on other grids or future regimes.

**Interval calibration drift:** 80% and 90% empirical residual ranges calibrated on 2023 reached 74.0% and 84.9% observed coverage on the 2024 test. They under-cover nominal levels by 6.0 and 5.1 percentage points respectively; they are empirical uncertainty ranges, not guarantees.

### Limits

No weather, holiday, fuel-mix, or supply covariates are used. Only PJM is served. Thresholds and load-shift controls are what-if assumptions, not causal effects. The source cache is static and the API's recent CSV-run cache is bounded in memory; restarting the service clears its cached run exports.

## Run locally

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). A clean clone includes the fitted model and validated observations. Only load the serialized model from a trusted checkout.

```powershell
git clone https://github.com/sashwattrital01-lgtm/gridcast.git
cd gridcast
uv sync --frozen --python 3.11 --dev
```

Start the API and dashboard in separate terminals from the repository root:

```powershell
uv run uvicorn gridcast.service.app:app --host 127.0.0.1 --port 8000
```

```powershell
uv run streamlit run streamlit_app.py --server.address=127.0.0.1 --server.port=8501
```

Open `http://127.0.0.1:8501`. To point the dashboard at a different API origin, set `GRIDCAST_API_URL` (for example `http://127.0.0.1:8000`). The dashboard reports unavailable service/artifact states explicitly; it does not fall back to bundled example forecasts.

### Docker

With Docker Compose v2, start both containers from the repository root.

```powershell
docker compose up --build --wait
```

Open [the dashboard](http://127.0.0.1:8501) or [the API explorer](http://127.0.0.1:8000/docs). Both ports bind to localhost. Run `docker compose down` to stop them.

### Optional source rebuild

Keep the published artifacts intact by using separate output paths. The source publisher can revise past observations and file checksums.

```powershell
uv run gridcast-fetch --raw-dir data/raw/refresh
uv run gridcast-build --raw-dir data/raw/refresh --artifacts-dir data/raw/rebuilt
```

## API

Base path: `/api/v1`.

| Route | Purpose |
|---|---|
| `GET /health` | Readiness, artifact integrity, source freshness and model version |
| `GET /catalog` | Region, UTC bounds, model metadata and source citation |
| `GET /metrics` | Validation and test metrics, denominators, coverage and horizon breakdown |
| `GET /quality` | Quality audit, domain exclusions and EIA source file revisions |
| `POST /forecast` | Validated 1–48-hour forecast, history, baselines, intervals and scenario |
| `GET /exports/{run_id}.csv` | Exact rows for a previously created forecast run |

The interactive API contract is available at `/docs` when the service is running. Unknown export run IDs return 404; missing or mismatched artifacts fail readiness rather than returning success-shaped empty values.

## Quality gates

```powershell
uv run ruff check src tests app_pages streamlit_app.py
uv run pytest -q
```

The tests cover EIA source integrity and anomaly exclusions, missing-window handling, temporal leakage, rolling-origin metric reconciliation, API field validation, run/CSV identity, and dashboard rendering against the API contract. CI runs lint and tests on Python 3.11.

## Screenshots and demo

The [desktop](docs/load-desk.png) and [mobile](docs/mobile.png) views show the default historical replay. The [model scorecard](docs/scorecard.png) shows the separate 2024 evaluation. This release runs locally. There is no hosted demo.

## Acknowledgment

Source: U.S. Energy Information Administration (December 27, 2026), Form EIA-930 Hourly Electric Grid Monitor, six-month bulk BALANCE files. Forecasts and analysis by GridCast.
