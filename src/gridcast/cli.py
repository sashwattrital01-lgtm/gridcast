"""Command-line entry points for GridCast data fetching and artifact building."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gridcast.analytics.pipeline import build_all_artifacts
from gridcast.config import ARTIFACTS_DIR, DATA_RAW_DIR, DEFAULT_REGION, DEFAULT_YEARS
from gridcast.ingestion.eia930 import download_eia930_balance_files


def build_artifacts() -> None:
    """Validate cached EIA-930 data, train models, backtest, and write artifacts."""
    parser = argparse.ArgumentParser(description="Build GridCast analytical artifacts.")
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--region", type=str, default=DEFAULT_REGION)
    parser.add_argument("--skip-raw-hash-check", action="store_true")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    result = build_all_artifacts(
        raw_dir=args.raw_dir,
        artifacts_dir=args.artifacts_dir,
        region=args.region,
        verify_raw_hashes=not args.skip_raw_hash_check,
        random_state=args.random_state,
    )
    print(json.dumps(result, indent=2))


def fetch_data() -> None:
    """Download official EIA Form 930 six-month bulk BALANCE CSV files."""
    parser = argparse.ArgumentParser(description="Fetch official EIA-930 BALANCE CSVs.")
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR)
    parser.add_argument("--region", type=str, default=DEFAULT_REGION)
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        default=list(DEFAULT_YEARS),
        help="Years to download from the official EIA index.",
    )
    args = parser.parse_args()

    manifest = download_eia930_balance_files(
        raw_dir=args.raw_dir,
        years=tuple(args.years),
        region=args.region,
    )
    print(json.dumps({"downloaded_periods": len(manifest["periods"])}, indent=2))
