# GridCast — shared project context

## Objective

Build a reproducible, locally runnable analytics product that forecasts hourly PJM regional load and exposes forecast uncertainty and peak-demand risk. The project is for operational analysis and education, not dispatch or a safety-critical grid-control decision.

## Decision question

How accurately can a model forecast the next 24 hours of hourly load, relative to a seasonal-naive baseline, using only observations available at forecast time? When does the forecast exceed a user-selected operational threshold?

## Source and data safeguards

- Primary source: the U.S. Energy Information Administration (EIA) Form 930 six-month bulk balance CSVs. The file index is `https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_File_List_Meta.csv`; retrieve `CONTENT_FILENAME` values from that index under `https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/`. EIA's [Grid Monitor documentation](https://www.eia.gov/electricity/gridmonitor/about) describes hourly demand and the bulk files. EIA's [reuse policy](https://www.eia.gov/about/copyrights_reuse.php) permits use and distribution with acknowledgment; verify whether any third-party source restrictions apply to the selected EIA-930 series before publishing derived results.
- Do not use PJM Data Miner for a public source artifact without the required active membership: its terms restrict redistribution of Data Miner data and data derived from it. The reel-linked [Kaggle/IEEE historical series](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) is an alternative only if its exact provenance, vintage, and redistribution rights are verified.
- The lead directly streamed `EIA930_BALANCE_2024_Jul_Dec.csv`: its schema includes `Balancing Authority`, `Data Date`, `Hour Number`, `Local Time at End of Hour`, `UTC Time at End of Hour`, `Demand Forecast (MW)`, and `Demand (MW)`. Filtering `Balancing Authority == "PJM"` yielded 4,417 rows from 2024-07-01 through 2024-12-31. All 4,417 UTC end-of-hour timestamps were unique and one hour apart; 25 `Demand (MW)` values were missing; observed demand ranged from 56,260 to 153,121 MW. Treat this as a source-audit sample, not the full training dataset or a model result.
- The lead cached the 12 EIA balance files covering 2019-01 through 2024-12 in ignored `data/raw/`. The source index, per-file `LAST_UPDATED`/`LAST_REVISED`, retrieval date, sizes, SHA-256 values, and PJM counts are recorded in `data/raw/eia930_intake_manifest.json`. Initial filtering found 52,608 PJM rows and 142 missing demand values across this six-year archive set. Use these exact cached inputs for the first reproducible build; do not claim 2015–2018 coverage or refresh a source vintage without recording the change.
- For each file actually used, record its EIA index row, retrieval date, `LAST_UPDATED` and `LAST_REVISED` values, original filename, terms, byte size, SHA-256, columns, unit, time basis, row counts, and exclusions. Do not silently substitute another region or vintage.
- Keep downloaded rows in ignored `data/raw/`. Do not commit raw data. Do not generate fake load data or present a simulator as observed PJM. If a download or rights check fails, show a clear actionable error and do not claim a fresh dataset.
- Data quality checks must cover parseable UTC timestamps, duplicate hours, missing intervals, missing/non-positive load, sort order, and local daylight-saving ambiguities. Use UTC for sequence and preserve source local-time fields. Never silently interpolate the 25 missing sample loads; report and exclude invalid target windows or use an explicit, prior-only documented treatment.

## Modeling contract

- Unit of observation: one region and one hourly timestamp; target is the source load value in its documented unit (expected MW; verify from source).
- Forecast origin: the last observed hour. Forecast horizon: configurable, default 24 consecutive hours.
- Features: only calendar values and lag/rolling summaries computed from values available at the origin. No future target values or full-series normalization.
- Baselines: seasonal-naive (same hour previous day and previous week where available) and a training-mean benchmark.
- Candidate: XGBoost regressor if available in the locked environment; otherwise use a documented scikit-learn gradient-boosting model. Do not conceal a failed optional dependency with a fake fallback.
- Split: use the contiguous verified 2019–2024 EIA PJM archive set in `data/raw/`, with chronological train/validation/test, then rolling-origin backtests over the test period. Fit transforms and select hyperparameters on earlier data only. Document the actual source coverage; do not claim a long-range test if only a subset was used.
- Report MAE, RMSE, MASE, peak-hour error, and empirical interval coverage/width if prediction intervals are implemented. Metrics must reconcile to exported out-of-time predictions.
- An operational threshold and shock slider are scenario assumptions, not predictions or causal effects. Keep modeled scenario outputs clearly separate from historical validation.

## API contract

- `GET /api/v1/health`: service readiness, data freshness, model version, and source manifest status.
- `GET /api/v1/catalog`: region, available date range, units, source citation, evaluation period, and model metadata.
- `POST /api/v1/forecast`: accepts `region`, `origin`, `horizon_hours` (1–48), and an optional peak threshold. Returns normalized inputs, observed history, timestamped forecast points, intervals when available, peak flags, and a reproducible run ID.
- `GET /api/v1/metrics`: baseline and candidate metrics with exact test window, units, denominators, and interval definitions.
- `GET /api/v1/exports/{run_id}.csv`: the exact forecast/evidence rows for that run; reject unknown run IDs.

Validate all bounds and return explicit field errors. The service must not claim that a forecast is fresh when the source or artifact is stale. Never return a success-shaped empty result when the source/model is missing.

## Ownership and handoff

- Analytical core owner: OpenCode. Read this file before touching the project. Own ingestion, data checks, EDA, baselines, training/evaluation artifacts, service, and focused tests.
- Lead/orchestrator: owns proposal scope, source review, independent acceptance, web interface, accessibility, end-to-end reconciliation, README, CI, and publication.
- A core handoff must append: files changed, source version/hash, schema and units, temporal split, feature cutoff, artifact hash, API schema, commands and results, known limits, commit SHA, and next owner.
- Do not begin frontend integration until the lead verifies the 50% core gate. Keep raw source rows and secrets out of Git.

## Analytical core handoff — 28 December 2026 (feat/analytics)

### Summary & changed paths
- Branch: `feat/analytics` (baseline before this handoff: `1c1bfb2`, earlier setup `065fd79`).
- Core implementation:
  - `pyproject.toml`, `uv.lock`: pinned Python `>=3.11,<3.13` environment (`uv 0.13.7` / CPython `3.11.18`), `polars==1.44.2`, `xgboost==3.2.0`, `scikit-learn==1.9.1`, `fastapi==0.169.1`, `pydantic==2.14.4`, `numpy==2.4.6`, `httpx==0.29.0`, `joblib==1.6.0`, `uvicorn==0.58.0`, dev `pytest==8.4.2`, `ruff==0.17.8`.
  - `src/gridcast/config.py`: source URLs, acknowledgment/reuse policy metadata, domain bounds, chronological UTC split boundaries, and artifact filenames.
  - `src/gridcast/cli.py`: `gridcast-build` and `gridcast-fetch` CLI entry points.
  - `src/gridcast/ingestion/eia930.py`: official EIA index parser, bounded-retry atomic downloader (retains verified cache on failure), SHA-256 & byte-size manifest verifier, strict UTC timestamp/numeric/duplicate/gap/DST audit, and non-imputing dual outlier screening.
  - `src/gridcast/analytics/eda.py`: yearly/monthly/diurnal/weekday profiles, exclusion streak statistics, valid distribution quantiles, and EIA published forecast reference diagnostic (never used as a feature).
  - `src/gridcast/analytics/features.py`: origin-safe 39-feature builder (horizon, target/origin calendar encodings, lags 0..336h, seasonal anchors strictly `<= origin`, diffs, strict rolling 6/24/168h summaries) shared identically between training/backtest evaluation and FastAPI inference.
  - `src/gridcast/analytics/modeling.py`: baselines (`training_mean`, `seasonal_naive_24h`, `seasonal_naive_168h`), residual-over-`seasonal_naive_24h` gradient-boosted candidates (`sklearn_hgb_residual`, `xgboost_residual`), validation-only model selection, validation-calibrated empirical residual quantile intervals (80% & 90% nominal), rolling-origin backtest, peak-hour metrics, and per-horizon breakdown.
  - `src/gridcast/analytics/pipeline.py`: offline atomic build pipeline producing versioned artifacts and SHA-256 checksum manifest.
  - `src/gridcast/service/schemas.py`, `src/gridcast/service/store.py`, `src/gridcast/service/app.py`: typed FastAPI routes (`/api/v1/health`, `/api/v1/catalog`, `/api/v1/forecast`, `/api/v1/metrics`, `/api/v1/exports/{run_id}.csv`), deterministic SHA-256 run IDs, bounded LRU export cache, explicit `insufficient_valid_observations` empty response (never fabricated zeros), field-level 422 errors, and 503 readiness guard on missing/tampered artifacts.
  - `artifacts/`: `observations.parquet`, `source_manifest.json`, `eda_summary.json`, `model_bundle.joblib`, `metrics.json`, `backtest_predictions.parquet`, `backtest_predictions.csv`, `checksums.json`.
  - `tests/`: `test_ingestion.py`, `test_features_and_modeling.py`, `test_service_and_exports.py`.
  - `Dockerfile`, `.github/workflows/ci.yml`: Python 3.11 container recipe and CI lint/test workflow (local Docker CLI is absent in this environment; container build/run is **unverified locally**).
- Raw cache (`data/raw/*.csv` and `data/raw/eia930_intake_manifest.json`) remains ignored and untracked.

### Source version, hashes, schema, and anomaly handling
- Index URL: `https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_File_List_Meta.csv` (SHA-256 `af7fc576985c09a0f5d676c7a5305902f5dcdd83d2d179a59c513c5632ce2bd6`, downloaded `2026-12-28T09:01:40Z`).
- 12 verified six-month `BALANCE` CSVs (`2019-01` through `2024-12`), balancing authority `PJM` (`eia_region = MIDA`), unit `MW`, sequence clock UTC end-of-hour (`2019-01-01T06:00:00+00:00` to `2025-01-01T05:00:00+00:00`; 6 trailing UTC hours on `2025-01-01` correspond to local `Data Date = 12/31/2024` Hours 19–24 EST).
- Audit totals: **52,608** rows, **52,457** valid, **151** excluded (**142** blank/missing `Demand (MW)`, **0** non-positive, **9** anomalous high values). **0** unparseable UTC timestamps, **0** duplicate UTC timestamps, **0** UTC hourly gaps (all 52,607 consecutive steps are strictly 3,600 s). **6** DST fall-back repeated `Local Time at End of Hour` values (`01:00:00 AM`) and **6** `Hour Number == 25` rows are preserved and audited while UTC remains monotonic.
- Non-imputing dual screening rule: (1) explicit domain bound `0 < Demand (MW) <= 200,000 MW`; (2) cluster-aware consistency rule flagging `demand_raw_mw > 1.5 * eia_demand_forecast_mw AND demand_raw_mw > 1.5 * centered 13h rolling median` (immune to multi-hour corruption runs). On this archive both rules independently flag the **exact same 9 rows** (and valid `demand_mw` is set to `null`; no `eia_demand_imputed_mw` or EIA adjusted/imputed columns are loaded or exposed):
  - `2019-12-11T20:00:00+00:00` (`EIA930_BALANCE_2019_Jul_Dec.csv`): `417,669 MW` (forecast `97,165`, ratio `4.30×`, neighbors `99,567` / `99,613`)
  - `2020-04-10T04:00:00+00:00` (`EIA930_BALANCE_2020_Jan_Jun.csv`): `215,682 MW` (forecast `68,940`, ratio `3.13×`, neighbors `73,999` / `68,741`)
  - `2020-07-13T23:00:00+00:00` (`EIA930_BALANCE_2020_Jul_Dec.csv`): `224,345 MW` (forecast `118,248`, ratio `1.90×`, neighbors `128,526` / `122,315`)
  - `2020-07-24T16:00:00+00:00` (`EIA930_BALANCE_2020_Jul_Dec.csv`): `262,651 MW` (forecast `118,789`, ratio `2.21×`, neighbors `108,528` / `118,858`)
  - `2020-07-27T22:00:00+00:00` (`EIA930_BALANCE_2020_Jul_Dec.csv`): `245,799 MW` (forecast `142,887`, ratio `1.72×`, neighbors `144,562` / `142,446`)
  - `2020-09-03T21:00:00+00:00` (`EIA930_BALANCE_2020_Jul_Dec.csv`): `250,825 MW` (forecast `127,135`, ratio `1.97×`, neighbors `126,563` / `126,208`)
  - `2021-10-19T03:00:00+00:00` (`EIA930_BALANCE_2021_Jul_Dec.csv`): `1,527,760,000 MW` (forecast `73,530`, sentinel-scale run 1/3)
  - `2021-10-19T04:00:00+00:00` (`EIA930_BALANCE_2021_Jul_Dec.csv`): `2,147,480,000 MW` (forecast `70,134`, sentinel-scale run 2/3)
  - `2021-10-19T05:00:00+00:00` (`EIA930_BALANCE_2021_Jul_Dec.csv`): `431,044,000 MW` (forecast `67,665`, sentinel-scale run 3/3)
- Valid demand range after exclusions: `56,260–192,229 MW`. Borderline retained observations `>170,000 MW` (`2020-07-28T17:00:00+00:00`: `192,229 MW` vs `136,862` forecast, `1.40×`; `2020-07-29T21:00:00+00:00`: `176,085 MW` vs `144,563` forecast) plus `2019-12-12T22:00:00+00:00` (`155,276 MW` vs `106,488`, `1.46×`) are below the `1.5×` / `200,000 MW` rule and surfaced as diagnostics in `eda_summary.json` / `source_manifest.json`.
- **EIA reuse caveat**: acknowledgment required; third-party exceptions may apply under EIA reuse guidance.

### Temporal split, cutoff, modeling, and verified metrics
- Splits (UTC end-of-hour, strictly chronological, target-bounded):
  - **Train**: `2019-01-01T00:00:00+00:00` .. `2022-12-31T23:00:00+00:00` (`1,245,967` valid / `1,261,356` candidate pairs; `15,389` excluded: `6,048` insufficient history, `2,832` missing origin, `4,425` missing core anchor lag, `2,084` missing target). Stride 1 for `h=1..24`, stride 2 for `h=25..48`.
  - **Validation**: `2023-01-01T00:00:00+00:00` .. `2023-12-31T23:00:00+00:00` (`8,686` / `8,760` daily rolling-origin 24h pairs; `74` excluded). Used for champion selection and `h=1..48` residual quantile interval calibration (`17,342` / `17,496` pairs).
  - **Test**: `2024-01-01T00:00:00+00:00` .. `2024-12-31T23:00:00+00:00` (**8,642 / 8,784 = 98.38%** coverage across **364** distinct daily rolling origins; `142` excluded: `48` missing origin, `58` missing core anchor lag, `36` missing target).
- MASE denominators (computed strictly on valid train pairs): `mase_scale_24_mw = 4,916.2263 MW`, `mase_scale_168_mw = 7,806.2178 MW`, `train_mean_mw = 90,605.72 MW` (`34,979` valid train hours).
- Feature cutoff: strictly `<= origin_utc`; seasonal anchors use `target_idx - P * ceil(h / P) <= origin_idx` for all `h ∈ 1..48`. Future perturbation invariance verified by unit test.
- Selected model (by Validation 2023 MAE): **`xgboost_residual`** (`gridcast-eia930-pjm-xgboost_residual-t2024`), Val MAE `2,821.35 MW` vs `sklearn_hgb_residual` `2,877.45 MW`.

| Model | Val MAE (MW) | Test MAE (MW) | Test RMSE (MW) | Test MAPE (%) | Test MASE (24h) | Test Peak Load MAE (MW, 356 win) |
|---|---:|---:|---:|---:|---:|---:|
| `training_mean` | 10,609.21 | 11,827.95 | 15,692.75 | 12.341% | 2.4059 | 17,261.16 |
| `seasonal_naive_168h` | 6,667.24 | 8,903.44 | 12,130.71 | 9.265% | 1.8110 | 10,882.87 |
| `seasonal_naive_24h` | 4,467.48 | 4,674.29 | 6,275.99 | 4.960% | 0.9508 | 4,995.06 |
| `sklearn_hgb_residual` | 2,877.45 | 3,422.75 | 4,770.17 | 3.562% | 0.6962 | 4,034.40 |
| **`xgboost_residual`** | **2,821.35** | **3,237.27** | **4,488.20** | **3.399%** | **0.6585** | **3,689.71** |

- Test gain of `xgboost_residual`: `-1,437.02 MW` (**-30.74%**) MAE vs `seasonal_naive_24h`; `-5,666.17 MW` (**-63.64%**) MAE vs `seasonal_naive_168h`.
- **Prediction interval caveat (nominal vs observed, NOT a guarantee)**: empirical residual quantiles calibrated on 2023 validation residuals (`79.58%` / `89.52%` in-sample on 2023) achieved **74.00%** observed coverage for nominal 80% intervals (mean width `8,981.95 MW`) and **84.90%** observed coverage for nominal 90% intervals (mean width `11,925.96 MW`) on strictly held-out 2024 test data. This ~4.6–5.6pp undercoverage reflects out-of-time distribution shift/calibration drift and must be surfaced clearly in README and UI rather than framed as guaranteed coverage.

### Artifact checksums (`artifacts/checksums.json`, generated `2026-12-28T09:16:17Z`)
- `observations.parquet`: `724,855` B, `15a86d3441948739700d1a67cbc4bac8b4c4f4340777662cf84c21b455ee925c`
- `source_manifest.json`: `19,921` B, `f2c304f4cbdf38e6946c480b8994aa6c45eb332b876c2b1301548453910d16e8`
- `eda_summary.json`: `17,436` B, `316d74f1f103d571b7b30b21456dcd508d7637230bbfd3d08487ef1914e6a640`
- `model_bundle.joblib`: `193,500` B, `7831c657a4c0960d3f7eca4e7e9c1549a5733cfe0ae1bc44ae2fadb0a90a519c`
- `metrics.json`: `17,611` B, `25a1ec7e0cc520cee8039d0a83344ec4744a3c52a278ce1b1737eefa865e575b`
- `backtest_predictions.parquet`: `398,153` B, `5a31c2d77f4c45c8f244f219cb19038dba66b7e4782edcad7074d9f17a781517`
- `backtest_predictions.csv`: `1,602,274` B, `e64d26f38923edae118079e81c60051466d84e3404ec0f4b820452089aadd770`

### Known limitations & next owner
- No weather/temperature covariates, holidays, or fuel-mix features are included yet; load residuals spike on extreme heat/cold waves (driving the 2024 peak-load negative bias `-1,247.86 MW` and interval undercoverage).
- Only `PJM` balancing authority is built and served.
- CSV export cache (`/api/v1/exports/{run_id}.csv`) is bounded in-memory (LRU 256 runs); restarting the service clears cached run exports until re-requested.
- Local Docker CLI is absent in this workspace; `Dockerfile` and `.github/workflows/ci.yml` are provided but container build/run verification remains pending CI/external Docker host.
- **Next owner**: Lead/orchestrator — the 50% analytical core gate is now recorded as verified on `feat/ui` at `e863165` (22 tests, lint/format clean). UI is implemented as Streamlit (`feat/ui`: `e863165`, `a7f3f72`, `99becf2`), not the React `web/` path described in ARCHITECTURE.md. Remaining work: README finalization (Mermaid, setup, methodology, dataset citations, reuse acknowledgment), Docker/CI verification, accessibility/mobile/empty-state review, clean public clone check, and `gh repo create`/topics/public release.

### UI release verification — 28 December 2026 (feat/ui, after `a7f3f72`)
- `a7f3f72` added `GET /api/v1/quality` (9 excluded rows with provenance, 142 blanks, 151 total, 12 source files) plus a full Ruff/format cleanup pass across ingestion, modeling, tests, `pyproject.toml` and `uv.lock`.
- `e863165` added the Streamlit dashboard: `streamlit_app.py` entry point, `app_pages/{forecast,scorecard,data_quality}.py`, `src/gridcast/dashboard/{__init__,client,presentation,report}.py` (reportlab PDF export), `tests/test_dashboard.py`, `.streamlit/config.toml`, and the project `README.md`.
- `99becf2` added `.smoke/smoke_dashboard.py`, a live harness (API + all pages via `streamlit.testing.v1.AppTest`).
- Final gate: `ruff check` → "All checks passed!" (26 files, `line-length=100`); `ruff format --check` → "26 files already formatted"; `pytest -q` → **22 passed, 1 warning**; smoke → **9/9 green** (forecast POST 200, CSV export 200, three pages no exceptions). Quality endpoint verified live: 151 excluded (142 missing + 9 domain-bound), 0 duplicates, 0 UTC gaps, 6 repeated local times, 12 source files.
- Docker/CI, README finalization and public release remain on the lead.

## Publication handoff · 28 December 2026

The Streamlit dashboard requests a default run immediately, refetches on changes, clears stale results on failure and exposes CSV and PDF for the same run. Docker Compose launches the API and dashboard. The EIA files were revised December 27, 2026. This is a retrospective replay of that vintage. The 24-hour evaluation does not establish 48-hour accuracy. A dedicated public history excludes workstation-local handoffs. The README and ARCHITECTURE describe the release and supersede the preliminary delivery notes above.
