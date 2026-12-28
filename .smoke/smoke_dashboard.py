"""Live smoke test: API endpoints plus every Streamlit page rendering without exceptions."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("GRIDCAST_API_URL", "http://127.0.0.1:8000")


def main() -> int:
    import httpx

    client = httpx.Client(base_url=os.environ["GRIDCAST_API_URL"], timeout=30)
    checks: list[tuple[str, int]] = []

    def check(name: str, status: int) -> None:
        checks.append((name, status))
        print(f"  {'OK  ' if status == 200 else 'FAIL'} {name} -> {status}")

    check("GET /api/v1/health", client.get("/api/v1/health").status_code)
    check("GET /api/v1/catalog", client.get("/api/v1/catalog").status_code)
    check("GET /api/v1/quality", client.get("/api/v1/quality").status_code)
    check("GET /api/v1/metrics", client.get("/api/v1/metrics").status_code)
    resp = client.post(
        "/api/v1/forecast",
        json={"region": "PJM", "origin": "2024-12-31T23:00:00Z", "horizon_hours": 24},
    )
    check("POST /api/v1/forecast", resp.status_code)
    run_id = resp.json().get("run_id")
    if run_id:
        check(f"GET export {run_id}", client.get(f"/api/v1/exports/{run_id}.csv").status_code)
    else:
        print("  FAIL no run_id in forecast response")
        return 1

    client.close()
    from streamlit.testing.v1 import AppTest

    for page in ("forecast.py", "scorecard.py", "data_quality.py"):
        at = AppTest.from_file(str(ROOT / "app_pages" / page), default_timeout=60)
        try:
            at.run()
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL Streamlit page {page}: {exc}")
            checks.append((f"streamlit:{page}", 1))
            continue
        if at.error or not at.metric or (page == "forecast.py" and len(at.download_button) != 2):
            print(f"  FAIL Streamlit page {page} did not display the API response")
            checks.append((f"streamlit:{page}", 1))
        elif at.exception:
            for exc in at.exception:
                print(f"  FAIL Streamlit page {page}: {exc.value[:500]}")
            checks.append((f"streamlit:{page}", 1))
        else:
            print(f"  OK   Streamlit page {page}")
            checks.append((f"streamlit:{page}", 200))

    failures = [name for name, status in checks if status != 200]
    print()
    if failures:
        print(f"SMOKE FAILURES: {failures}")
        return 1
    print(f"SMOKE PASS: {len(checks)} checks green")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
