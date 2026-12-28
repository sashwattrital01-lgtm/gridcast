"""End-to-end offline analytical build pipeline writing versioned artifacts and checksums."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from gridcast.analytics.eda import compute_eda_summary
from gridcast.analytics.features import build_hourly_series
from gridcast.analytics.modeling import train_and_evaluate
from gridcast.config import (
    ARTIFACT_CHECKSUMS_JSON,
    ARTIFACTS_DIR,
    BACKTEST_PREDICTIONS_CSV,
    BACKTEST_PREDICTIONS_PARQUET,
    DATA_RAW_DIR,
    DEFAULT_REGION,
    EDA_SUMMARY_JSON,
    METRICS_JSON,
    MODEL_JOBLIB,
    OBSERVATIONS_PARQUET,
    SOURCE_MANIFEST_JSON,
    SplitConfig,
)
from gridcast.ingestion.eia930 import load_and_validate_cached_pjm, sha256_file


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def build_all_artifacts(
    raw_dir: Path = DATA_RAW_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    *,
    region: str = DEFAULT_REGION,
    split: SplitConfig | None = None,
    verify_raw_hashes: bool = True,
    random_state: int = 42,
    primary_stride: int = 1,
    extended_stride: int = 2,
) -> dict[str, Any]:
    """Run full ingestion -> validation -> EDA -> training -> backtest -> artifact build."""
    split = split or SplitConfig()
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ingestion & strict validation
    observations_df, source_manifest = load_and_validate_cached_pjm(
        raw_dir, region=region, verify_hashes=verify_raw_hashes
    )

    # 2. EDA & missingness/exclusion audit
    eda_summary = compute_eda_summary(observations_df, source_manifest)

    # 3. Contiguous hourly UTC grid & modeling/backtest
    hourly_series = build_hourly_series(observations_df)
    model_bundle, metrics_report, backtest_df = train_and_evaluate(
        hourly_series,
        split=split,
        random_state=random_state,
        primary_stride=primary_stride,
        extended_stride=extended_stride,
    )

    # Bind source digest summary into model & metrics metadata
    source_digest_payload = [
        {"file": f["file"], "sha256": f["sha256"]} for f in source_manifest["files"]
    ]
    model_bundle["source_index_sha256"] = source_manifest["index_sha256"]
    model_bundle["source_file_count"] = len(source_digest_payload)
    model_bundle["source_downloaded_at_utc"] = source_manifest["downloaded_at_utc"]
    metrics_report["source_index_sha256"] = source_manifest["index_sha256"]
    metrics_report["source_downloaded_at_utc"] = source_manifest["downloaded_at_utc"]
    metrics_report["source_file_count"] = len(source_digest_payload)

    # 4. Persist artifacts atomically
    obs_path = artifacts_dir / OBSERVATIONS_PARQUET
    manifest_path = artifacts_dir / SOURCE_MANIFEST_JSON
    eda_path = artifacts_dir / EDA_SUMMARY_JSON
    model_path = artifacts_dir / MODEL_JOBLIB
    metrics_path = artifacts_dir / METRICS_JSON
    bt_parquet_path = artifacts_dir / BACKTEST_PREDICTIONS_PARQUET
    bt_csv_path = artifacts_dir / BACKTEST_PREDICTIONS_CSV
    checksums_path = artifacts_dir / ARTIFACT_CHECKSUMS_JSON

    observations_df.write_parquet(obs_path)
    _atomic_write_text(manifest_path, json.dumps(source_manifest, indent=2) + "\n")
    _atomic_write_text(eda_path, json.dumps(eda_summary, indent=2) + "\n")

    model_tmp = model_path.with_suffix(".joblib.part")
    joblib.dump(model_bundle, model_tmp, compress=3)
    os.replace(model_tmp, model_path)

    _atomic_write_text(metrics_path, json.dumps(metrics_report, indent=2) + "\n")
    backtest_df.write_parquet(bt_parquet_path)
    backtest_df.write_csv(bt_csv_path)

    artifact_files = [
        obs_path,
        manifest_path,
        eda_path,
        model_path,
        metrics_path,
        bt_parquet_path,
        bt_csv_path,
    ]
    checksums = {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": model_bundle["model_version"],
        "source_index_sha256": source_manifest["index_sha256"],
        "artifacts": {
            p.name: {
                "size_bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            }
            for p in artifact_files
        },
    }
    _atomic_write_text(checksums_path, json.dumps(checksums, indent=2) + "\n")

    return {
        "model_version": model_bundle["model_version"],
        "selected_model": model_bundle["selected_model_name"],
        "artifacts_dir": str(artifacts_dir),
        "checksums": checksums,
        "test_metrics": metrics_report["test_metrics"],
        "test_coverage": metrics_report["test_coverage"],
        "quality": {
            k: source_manifest["quality"][k]
            for k in (
                "total_rows",
                "valid_rows",
                "total_excluded_rows",
                "raw_missing_demand_count",
                "domain_bound_excluded_count",
                "sentinel_scale_gt_1m_mw_count",
            )
        },
    }
