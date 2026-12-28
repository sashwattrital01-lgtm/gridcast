# GridCast — architecture

## Data flow

```mermaid
flowchart LR
    S[EIA Form 930 bulk CSV index and files] --> C[Verified local cache + source manifest]
    C --> Q[Schema, timestamp, gap and range checks]
    Q --> E[EDA and exclusions]
    Q --> F[Origin-safe lag/calendar features]
    F --> B[Seasonal-naive baseline]
    F --> M[Candidate forecaster]
    B --> V[Rolling-origin held-out evaluation]
    M --> V
    V --> A[FastAPI forecast and metrics]
    A --> W[Streamlit dashboard]
    W --> P[PDF from the forecast response]
    A --> X[Run-bound CSV]
    W --> T[API/UI/export reconciliation]
    X --> T
```

## Repository layout

```text
gridcast/
  CONTEXT.md
  ARCHITECTURE.md
  src/gridcast/
    ingestion/
    analytics/
    service/
  data/raw/                 ignored source files
  artifacts/                model, metrics, and source manifest
  tests/
  streamlit_app.py
  app_pages/
  compose.yaml
  docs/
  pyproject.toml
  uv.lock
  Dockerfile
```

## Runtime boundaries

- Ingestion validates before replacing a cached file, records a SHA-256 and retrieval time, and reports source errors explicitly.
- Ingestion uses EIA's published file index and its `LAST_UPDATED`/`LAST_REVISED` metadata to identify file revisions. It downloads only the selected source periods, filters the PJM balancing authority, and keeps raw bulk files in ignored storage. The UI shows the exact source period and retrieval vintage.
- Analytics separates source observations, fitted predictions, and user scenarios. All feature code is origin-safe and shared between evaluation and service inference.
- FastAPI serves metrics and forecasts from versioned artifacts. Each response records model/source versions and canonical inputs. CSV output uses the same run ID and rows as the UI.
- The client never invents or embeds load values. It renders returned series, statuses, metrics, and validation details; a failed request is visible and retryable.

## Failure modes and controls

| Failure | Required behavior |
|---|---|
| Source unavailable or schema changed | Retain only a previously verified cache with its stale date shown; otherwise return a clear service error. |
| Invalid/ambiguous timestamps or duplicate hours | Fail validation with counts and examples; do not silently aggregate or interpolate. |
| Missing model or mismatched feature schema | Fail readiness and forecast requests explicitly. |
| Invalid origin, horizon, region or threshold | Return a typed field-level 4xx response. |
| No qualifying forecast points | Return an explicit reason and empty typed series, not fabricated zeros. |
| Scenario changes | Recompute only the scenario presentation from the same forecast run and label assumptions; do not leak scenario inputs into training or test evidence. |

## Verification gates

1. **Core acceptance:** source checksum and schema manifest; data-quality report; train-only transforms; chronological split; baseline and candidate backtest; serialized model; tests for duplicate/missing hours, boundaries and leakage; API schema and CSV reconciliation.
2. **UI acceptance:** the full visible state is driven by API responses; controls validate; loading/error/stale/empty states are explicit; keyboard and phone layouts work; threshold scenarios are clearly labeled.
3. **Release acceptance:** frozen Python install, Ruff, pytest, Streamlit tests, Docker Compose smoke, API and export reconciliation, browser coverage, source attribution, clean public clone and GitHub Actions.
