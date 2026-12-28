"""EIA Form 930 bulk BALANCE CSV ingestion, verification, and quality validation."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from gridcast.config import (
    BORDERLINE_HIGH_DEMAND_MW,
    DEFAULT_REGION,
    DEFAULT_UNIT,
    DEFAULT_YEARS,
    EIA_ATTRIBUTION,
    EIA_BASE_URL,
    EIA_DOCS_URL,
    EIA_INDEX_FILENAME,
    EIA_INDEX_URL,
    EIA_INTAKE_MANIFEST_NAME,
    EIA_REUSE_POLICY_URL,
    MAX_VALID_DEMAND_MW,
    MIN_VALID_DEMAND_MW,
    REQUIRED_EIA_COLUMNS,
    SCHEMA_VERSION,
    SENTINEL_DEMAND_MW,
)

UTC_FORMAT = "%m/%d/%Y %I:%M:%S %p"
EXCLUSION_MISSING = "missing_demand"
EXCLUSION_NON_POSITIVE = "non_positive_demand"
EXCLUSION_EXCEEDS_MAX = "exceeds_max_domain_mw"
EXCLUSION_CLUSTER_SPIKE = "implausible_spike_vs_forecast_and_local_median"
SPIKE_RATIO_THRESHOLD = 1.5
ROBUST_LOCAL_WINDOW_HOURS = 13
MAX_EXAMPLE_ROWS = 20


class IngestionError(RuntimeError):
    """Base error for EIA-930 ingestion and validation failures."""


class SourceUnavailableError(IngestionError):
    """Raised when the EIA source or required local cache file is unavailable."""


class SourceIntegrityError(IngestionError):
    """Raised when file checksum, byte size, or required CSV schema verification fails."""


class DataQualityError(IngestionError):
    """Raised when unparseable timestamps, duplicate hours, or non-numeric loads occur."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_eia_index(index_path: Path) -> list[dict[str, str]]:
    """Parse EIA930_File_List_Meta.csv into normalized row dictionaries."""
    if not index_path.exists():
        raise SourceUnavailableError(f"EIA index file not found: {index_path}")
    with index_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise SourceIntegrityError(f"EIA index file has no header row: {index_path}")
        required = {"CONTENT_FILENAME", "DESCRIPTION", "YEAR", "PERIOD", "MONTHS"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise SourceIntegrityError(
                f"EIA index file missing required columns: {sorted(missing)}"
            )
        rows: list[dict[str, str]] = []
        for row in reader:
            rows.append({(k or "").strip(): (v or "").strip() for k, v in row.items()})
    return rows


def _download_with_retries(
    client: httpx.Client,
    url: str,
    dest_path: Path,
    *,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> tuple[int, str]:
    """Download URL to a temp file and atomically move to dest_path on success."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        fd, tmp_name = tempfile.mkstemp(prefix=".gridcast_", suffix=".part", dir=dest_path.parent)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            digest = hashlib.sha256()
            total_bytes = 0
            with client.stream("GET", url, follow_redirects=True) as response:
                if response.status_code != 200:
                    raise SourceUnavailableError(f"HTTP {response.status_code} downloading {url}")
                with tmp_path.open("wb") as out:
                    for chunk in response.iter_bytes():
                        if chunk:
                            out.write(chunk)
                            digest.update(chunk)
                            total_bytes += len(chunk)
            if total_bytes == 0:
                raise SourceIntegrityError(f"Downloaded empty file from {url}")
            os.replace(tmp_path, dest_path)
            return total_bytes, digest.hexdigest()
        except Exception as exc:
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(backoff_seconds * (2 ** (attempt - 1)))
    raise SourceUnavailableError(
        f"Failed downloading {url} after {max_retries} attempts: {last_error}"
    ) from last_error


def _validate_csv_header(csv_path: Path) -> list[str]:
    """Ensure required EIA-930 BALANCE columns exist in csv_path."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
    if not header:
        raise SourceIntegrityError(f"CSV file is empty: {csv_path}")
    missing = [col for col in REQUIRED_EIA_COLUMNS if col not in header]
    if missing:
        raise SourceIntegrityError(f"CSV file {csv_path.name} missing required columns: {missing}")
    return header


def download_eia930_balance_files(
    raw_dir: Path,
    *,
    years: tuple[int, ...] = DEFAULT_YEARS,
    region: str = DEFAULT_REGION,
    index_url: str = EIA_INDEX_URL,
    base_url: str = EIA_BASE_URL,
    max_retries: int = 3,
    timeout_seconds: float = 60.0,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Fetch EIA index and selected six-month BALANCE CSVs into raw_dir atomically.

    Existing verified files are retained if any download attempt fails.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    index_path = raw_dir / EIA_INDEX_FILENAME
    year_set = {str(y) for y in years}
    retrieved_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    with httpx.Client(timeout=timeout_seconds, transport=transport) as client:
        _, index_sha256 = _download_with_retries(
            client, index_url, index_path, max_retries=max_retries
        )
        index_rows = load_eia_index(index_path)
        selected = [
            row
            for row in index_rows
            if row.get("DESCRIPTION", "").upper() == "BALANCE" and row.get("YEAR") in year_set
        ]
        if not selected:
            raise SourceUnavailableError(
                f"No BALANCE files found in EIA index for years {sorted(year_set)}"
            )
        selected.sort(key=lambda r: (int(r["YEAR"]), int(r["PERIOD"])))

        periods: list[dict[str, Any]] = []
        for row in selected:
            filename = row["CONTENT_FILENAME"]
            url = f"{base_url.rstrip('/')}/{filename}"
            dest = raw_dir / filename
            tmp_fd, tmp_name = tempfile.mkstemp(
                prefix=".gridcast_csv_", suffix=".part", dir=raw_dir
            )
            os.close(tmp_fd)
            tmp_path = Path(tmp_name)
            try:
                size_bytes, digest = _download_with_retries(
                    client, url, tmp_path, max_retries=max_retries
                )
                _validate_csv_header(tmp_path)
                os.replace(tmp_path, dest)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

            df_all = pl.read_csv(
                dest,
                columns=["Balancing Authority", "Data Date", "Demand (MW)"],
                schema_overrides={
                    "Balancing Authority": pl.Utf8,
                    "Data Date": pl.Utf8,
                    "Demand (MW)": pl.Utf8,
                },
                ignore_errors=False,
            )
            df_reg = df_all.filter(pl.col("Balancing Authority") == region)
            missing_demand = int(
                df_reg.filter(
                    pl.col("Demand (MW)").is_null()
                    | (pl.col("Demand (MW)").str.strip_chars() == "")
                ).height
            )
            dates = df_reg["Data Date"].drop_nulls().to_list()
            periods.append(
                {
                    "file": filename,
                    "url": url,
                    "year": row["YEAR"],
                    "period": row["PERIOD"],
                    "months": row["MONTHS"],
                    "last_updated": row.get("LAST_UPDATED", ""),
                    "last_revised": row.get("LAST_REVISED", ""),
                    "size_bytes": size_bytes,
                    "sha256": digest,
                    "rows_all": int(df_all.height),
                    "pjm_rows": int(df_reg.height),
                    "pjm_missing_demand": missing_demand,
                    "first_data_date": dates[0] if dates else None,
                    "last_data_date": dates[-1] if dates else None,
                }
            )

    manifest = {
        "index_url": index_url,
        "index_sha256": index_sha256,
        "downloaded_at_utc": retrieved_at,
        "source_acknowledgment": EIA_ATTRIBUTION,
        "periods": periods,
    }
    manifest_path = raw_dir / EIA_INTAKE_MANIFEST_NAME
    manifest_tmp = manifest_path.with_suffix(".json.part")
    manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(manifest_tmp, manifest_path)
    return manifest


def verify_cached_manifest(
    raw_dir: Path,
    *,
    manifest_path: Path | None = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Load and verify the local EIA-930 intake manifest and cached files."""
    path = manifest_path or (raw_dir / EIA_INTAKE_MANIFEST_NAME)
    if not path.exists():
        raise SourceUnavailableError(
            f"Local EIA intake manifest not found at {path}. "
            "Run `gridcast-fetch` to download official EIA-930 bulk files."
        )
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SourceIntegrityError(f"Invalid JSON in intake manifest {path}: {exc}") from exc

    periods = manifest.get("periods")
    if not isinstance(periods, list) or not periods:
        raise SourceIntegrityError(f"Intake manifest {path} contains no period entries")

    index_path = raw_dir / EIA_INDEX_FILENAME
    if verify_hashes and manifest.get("index_sha256"):
        if not index_path.exists():
            raise SourceUnavailableError(f"Missing cached EIA index file: {index_path}")
        actual_index_sha = sha256_file(index_path)
        if actual_index_sha != manifest["index_sha256"]:
            raise SourceIntegrityError(
                f"SHA-256 mismatch for {index_path.name}: "
                f"expected {manifest['index_sha256']}, got {actual_index_sha}"
            )

    for entry in periods:
        csv_path = raw_dir / entry["file"]
        if not csv_path.exists():
            raise SourceUnavailableError(f"Missing cached EIA CSV file: {csv_path}")
        actual_size = csv_path.stat().st_size
        if "size_bytes" in entry and actual_size != int(entry["size_bytes"]):
            raise SourceIntegrityError(
                f"Byte size mismatch for {csv_path.name}: expected "
                f"{entry['size_bytes']}, got {actual_size}"
            )
        if verify_hashes and entry.get("sha256"):
            actual_sha = sha256_file(csv_path)
            if actual_sha != entry["sha256"]:
                raise SourceIntegrityError(
                    f"SHA-256 mismatch for {csv_path.name}: expected "
                    f"{entry['sha256']}, got {actual_sha}"
                )
    return manifest


def _format_utc_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC).isoformat()


def _parse_numeric_column(expr: pl.Expr) -> pl.Expr:
    """Clean commas/whitespace and convert blank strings to null before casting to Float64."""
    cleaned = expr.str.strip_chars().str.replace_all(",", "")
    return (
        pl.when(cleaned.is_null() | (cleaned == ""))
        .then(None)
        .otherwise(cleaned)
        .cast(pl.Float64, strict=False)
    )


def load_and_validate_cached_pjm(
    raw_dir: Path,
    *,
    region: str = DEFAULT_REGION,
    manifest_path: Path | None = None,
    verify_hashes: bool = True,
    min_demand_exclusive_mw: float = MIN_VALID_DEMAND_MW,
    max_demand_inclusive_mw: float = MAX_VALID_DEMAND_MW,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load, validate, and audit cached EIA-930 BALANCE files for one balancing authority.

    Raw files are never mutated. Missing, non-positive, and out-of-domain demand values are
    flagged with explicit ``exclusion_reason`` values and set to null in ``demand_mw`` rather
    than interpolated or silently repaired.
    """
    manifest = verify_cached_manifest(
        raw_dir, manifest_path=manifest_path, verify_hashes=verify_hashes
    )

    period_frames: list[pl.DataFrame] = []
    file_records: list[dict[str, Any]] = []
    optional_audit_cols = ("Region",)

    for entry in manifest["periods"]:
        csv_path = raw_dir / entry["file"]
        header = _validate_csv_header(csv_path)
        read_cols = list(REQUIRED_EIA_COLUMNS) + [c for c in optional_audit_cols if c in header]

        raw_df = pl.read_csv(
            csv_path,
            columns=read_cols,
            schema_overrides={c: pl.Utf8 for c in read_cols},
            ignore_errors=False,
        )
        raw_row_count = int(raw_df.height)
        reg_df = raw_df.filter(pl.col("Balancing Authority") == region)
        if reg_df.height == 0:
            raise DataQualityError(
                f"No rows found for Balancing Authority == {region!r} in {csv_path.name}"
            )

        # Ensure optional audit columns exist consistently across all files
        for opt_col in optional_audit_cols:
            if opt_col not in reg_df.columns:
                reg_df = reg_df.with_columns(pl.lit(None, dtype=pl.Utf8).alias(opt_col))

        reg_df = reg_df.with_columns(
            pl.lit(entry["file"]).alias("source_file"),
            pl.lit(entry.get("last_updated", "")).alias("last_updated"),
            pl.lit(entry.get("last_revised", "")).alias("last_revised"),
        )
        period_frames.append(reg_df)
        file_records.append(
            {
                "file": entry["file"],
                "url": entry.get("url", ""),
                "year": entry.get("year", ""),
                "period": entry.get("period", ""),
                "months": entry.get("months", ""),
                "last_updated": entry.get("last_updated", ""),
                "last_revised": entry.get("last_revised", ""),
                "size_bytes": int(entry.get("size_bytes", csv_path.stat().st_size)),
                "sha256": entry.get("sha256", sha256_file(csv_path)),
                "rows_all": raw_row_count,
                "region_rows": int(reg_df.height),
                "first_data_date": entry.get("first_data_date"),
                "last_data_date": entry.get("last_data_date"),
            }
        )

    combined = pl.concat(period_frames, how="vertical")

    # Parse timestamps strictly (naive UTC representation; avoids Windows tzdata dependency)
    parsed = combined.with_columns(
        pl.col("UTC Time at End of Hour")
        .str.strip_chars()
        .str.strptime(pl.Datetime("us"), UTC_FORMAT, strict=False)
        .alias("utc_time_end_of_hour"),
        _parse_numeric_column(pl.col("Demand (MW)")).alias("demand_raw_mw"),
        _parse_numeric_column(pl.col("Demand Forecast (MW)")).alias("eia_demand_forecast_mw"),
    )

    # 1. Fail on unparseable UTC timestamps
    bad_ts = parsed.filter(pl.col("utc_time_end_of_hour").is_null())
    if bad_ts.height > 0:
        examples = (
            bad_ts.select(["source_file", "Data Date", "Hour Number", "UTC Time at End of Hour"])
            .head(MAX_EXAMPLE_ROWS)
            .to_dicts()
        )
        raise DataQualityError(
            f"Found {bad_ts.height} unparseable UTC timestamps. Examples: {examples}"
        )

    # 2. Fail on non-numeric, non-blank Demand (MW) strings
    bad_num = parsed.filter(
        pl.col("Demand (MW)").is_not_null()
        & (pl.col("Demand (MW)").str.strip_chars() != "")
        & pl.col("demand_raw_mw").is_null()
    )
    if bad_num.height > 0:
        examples = (
            bad_num.select(["source_file", "UTC Time at End of Hour", "Demand (MW)"])
            .head(MAX_EXAMPLE_ROWS)
            .to_dicts()
        )
        raise DataQualityError(
            f"Found {bad_num.height} non-numeric Demand (MW) values. Examples: {examples}"
        )

    # 3. Fail on duplicate UTC end-of-hour timestamps
    dup_groups = (
        parsed.group_by("utc_time_end_of_hour")
        .len()
        .filter(pl.col("len") > 1)
        .sort("utc_time_end_of_hour")
    )
    if dup_groups.height > 0:
        examples = [
            {
                "utc_time_end_of_hour": _format_utc_iso(r["utc_time_end_of_hour"]),
                "count": int(r["len"]),
            }
            for r in dup_groups.head(MAX_EXAMPLE_ROWS).to_dicts()
        ]
        raise DataQualityError(
            f"Found {dup_groups.height} duplicate UTC hourly timestamps. Examples: {examples}"
        )

    # 4. Sort check and canonical UTC ordering
    was_unsorted = bool(not parsed["utc_time_end_of_hour"].is_sorted())
    ordered = parsed.sort("utc_time_end_of_hour")

    # 5. Apply explicit, non-imputing domain + cluster-aware consistency flags.
    # Centered 13-hour rolling median is robust to multi-hour (e.g., 3-hour) corruption runs
    # unlike immediate +/-1h neighbors, which mask the edges of a consecutive spike cluster.
    ordered = ordered.with_columns(
        pl.col("demand_raw_mw")
        .rolling_median(window_size=ROBUST_LOCAL_WINDOW_HOURS, center=True, min_samples=3)
        .alias("_local_median_13h_mw"),
    )
    cluster_spike_cond = (
        pl.col("demand_raw_mw").is_not_null()
        & pl.col("eia_demand_forecast_mw").is_not_null()
        & (pl.col("eia_demand_forecast_mw") > 0)
        & pl.col("_local_median_13h_mw").is_not_null()
        & (pl.col("_local_median_13h_mw") > 0)
        & (pl.col("demand_raw_mw") > SPIKE_RATIO_THRESHOLD * pl.col("eia_demand_forecast_mw"))
        & (pl.col("demand_raw_mw") > SPIKE_RATIO_THRESHOLD * pl.col("_local_median_13h_mw"))
    )

    exclusion_expr = (
        pl.when(pl.col("demand_raw_mw").is_null())
        .then(pl.lit(EXCLUSION_MISSING))
        .when(pl.col("demand_raw_mw") <= min_demand_exclusive_mw)
        .then(pl.lit(EXCLUSION_NON_POSITIVE))
        .when(pl.col("demand_raw_mw") > max_demand_inclusive_mw)
        .then(pl.lit(EXCLUSION_EXCEEDS_MAX))
        .when(cluster_spike_cond)
        .then(pl.lit(EXCLUSION_CLUSTER_SPIKE))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
    )

    validated = ordered.with_columns(
        exclusion_expr.alias("exclusion_reason"),
    ).with_columns(
        pl.col("exclusion_reason").is_null().alias("is_valid_observation"),
        pl.when(pl.col("exclusion_reason").is_null())
        .then(pl.col("demand_raw_mw"))
        .otherwise(pl.lit(None, dtype=pl.Float64))
        .alias("demand_mw"),
        pl.col("Balancing Authority").alias("balancing_authority"),
        pl.col("Region").alias("eia_region"),
        pl.col("Data Date").alias("data_date"),
        pl.col("Hour Number").alias("hour_number"),
        pl.col("Local Time at End of Hour").alias("local_time_end_of_hour"),
    )

    # 6. Audit UTC hourly gaps (strictly 3600s apart)
    gap_df = (
        validated.select(
            pl.col("utc_time_end_of_hour").alias("curr_ts"),
            pl.col("utc_time_end_of_hour").shift(1).alias("prev_ts"),
        )
        .with_columns(((pl.col("curr_ts") - pl.col("prev_ts")).dt.total_seconds()).alias("delta_s"))
        .filter(pl.col("delta_s").is_not_null() & (pl.col("delta_s") != 3600))
    )
    missing_interval_count = int(
        sum(max(int(r["delta_s"] // 3600) - 1, 0) for r in gap_df.to_dicts())
    )
    gap_examples = [
        {
            "from_utc": _format_utc_iso(r["prev_ts"]),
            "to_utc": _format_utc_iso(r["curr_ts"]),
            "gap_hours": round(float(r["delta_s"]) / 3600.0, 2),
        }
        for r in gap_df.head(MAX_EXAMPLE_ROWS).to_dicts()
    ]

    # 7. Audit DST / local-time ambiguities
    local_dups = (
        validated.group_by("local_time_end_of_hour")
        .len()
        .filter(pl.col("len") > 1)
        .sort("local_time_end_of_hour")
    )
    hour_25_rows = int(validated.filter(pl.col("hour_number") == "25").height)

    # 8. Build detailed per-file quality stats & excluded-row provenance
    per_file_stats = {
        r["source_file"]: r
        for r in validated.group_by("source_file")
        .agg(
            pl.len().alias("rows"),
            pl.col("utc_time_end_of_hour").min().alias("utc_min"),
            pl.col("utc_time_end_of_hour").max().alias("utc_max"),
            (pl.col("exclusion_reason") == EXCLUSION_MISSING).sum().alias("missing_demand"),
            (pl.col("exclusion_reason") == EXCLUSION_NON_POSITIVE)
            .sum()
            .alias("non_positive_demand"),
            pl.col("exclusion_reason")
            .is_in([EXCLUSION_EXCEEDS_MAX, EXCLUSION_CLUSTER_SPIKE])
            .sum()
            .alias("domain_bound_excluded"),
        )
        .to_dicts()
    }
    for rec in file_records:
        st = per_file_stats.get(rec["file"], {})
        rec["observed_utc_min"] = _format_utc_iso(st.get("utc_min"))
        rec["observed_utc_max"] = _format_utc_iso(st.get("utc_max"))
        rec["missing_demand"] = int(st.get("missing_demand", 0))
        rec["non_positive_demand"] = int(st.get("non_positive_demand", 0))
        rec["domain_bound_excluded"] = int(st.get("domain_bound_excluded", 0))

    exceed_df = validated.with_columns(
        pl.col("demand_raw_mw").shift(1).alias("prev_hour_raw_mw"),
        pl.col("demand_raw_mw").shift(-1).alias("next_hour_raw_mw"),
    ).filter(pl.col("exclusion_reason").is_in([EXCLUSION_EXCEEDS_MAX, EXCLUSION_CLUSTER_SPIKE]))
    sentinel_df = exceed_df.filter(pl.col("demand_raw_mw") > SENTINEL_DEMAND_MW)
    cluster_flag_df = exceed_df.filter(pl.col("exclusion_reason") == EXCLUSION_CLUSTER_SPIKE)
    domain_excluded_rows = [
        {
            "source_file": r["source_file"],
            "utc_time_end_of_hour": _format_utc_iso(r["utc_time_end_of_hour"]),
            "local_time_end_of_hour": r["local_time_end_of_hour"],
            "data_date": r["data_date"],
            "hour_number": r["hour_number"],
            "demand_raw_mw": float(r["demand_raw_mw"]),
            "eia_demand_forecast_mw": (
                float(r["eia_demand_forecast_mw"])
                if r["eia_demand_forecast_mw"] is not None
                else None
            ),
            "ratio_to_forecast": (
                round(float(r["demand_raw_mw"]) / float(r["eia_demand_forecast_mw"]), 2)
                if (
                    r["eia_demand_forecast_mw"] is not None
                    and float(r["eia_demand_forecast_mw"]) > 0
                )
                else None
            ),
            "local_median_13h_mw": (
                round(float(r["_local_median_13h_mw"]), 2)
                if r["_local_median_13h_mw"] is not None
                else None
            ),
            "ratio_to_local_median_13h": (
                round(float(r["demand_raw_mw"]) / float(r["_local_median_13h_mw"]), 2)
                if r["_local_median_13h_mw"] is not None and float(r["_local_median_13h_mw"]) > 0
                else None
            ),
            "prev_hour_raw_mw": (
                float(r["prev_hour_raw_mw"]) if r["prev_hour_raw_mw"] is not None else None
            ),
            "next_hour_raw_mw": (
                float(r["next_hour_raw_mw"]) if r["next_hour_raw_mw"] is not None else None
            ),
            "category": (
                "sentinel_scale_gt_1m_mw"
                if float(r["demand_raw_mw"]) > SENTINEL_DEMAND_MW
                else "upper_bound_corruption_mw"
                if r["exclusion_reason"] == EXCLUSION_EXCEEDS_MAX
                else "cluster_consistent_spike_mw"
            ),
            "exclusion_reason": r["exclusion_reason"],
        }
        for r in exceed_df.select(
            [
                "source_file",
                "utc_time_end_of_hour",
                "local_time_end_of_hour",
                "data_date",
                "hour_number",
                "demand_raw_mw",
                "eia_demand_forecast_mw",
                "_local_median_13h_mw",
                "prev_hour_raw_mw",
                "next_hour_raw_mw",
                "exclusion_reason",
            ]
        ).to_dicts()
    ]

    borderline_df = validated.with_columns(
        pl.col("demand_raw_mw").shift(1).alias("prev_hour_raw_mw"),
        pl.col("demand_raw_mw").shift(-1).alias("next_hour_raw_mw"),
    ).filter(pl.col("is_valid_observation") & (pl.col("demand_mw") > BORDERLINE_HIGH_DEMAND_MW))
    borderline_rows = [
        {
            "source_file": r["source_file"],
            "utc_time_end_of_hour": _format_utc_iso(r["utc_time_end_of_hour"]),
            "demand_mw": float(r["demand_mw"]),
            "eia_demand_forecast_mw": (
                float(r["eia_demand_forecast_mw"])
                if r["eia_demand_forecast_mw"] is not None
                else None
            ),
            "prev_hour_raw_mw": (
                float(r["prev_hour_raw_mw"]) if r["prev_hour_raw_mw"] is not None else None
            ),
            "next_hour_raw_mw": (
                float(r["next_hour_raw_mw"]) if r["next_hour_raw_mw"] is not None else None
            ),
        }
        for r in borderline_df.select(
            [
                "source_file",
                "utc_time_end_of_hour",
                "demand_mw",
                "eia_demand_forecast_mw",
                "prev_hour_raw_mw",
                "next_hour_raw_mw",
            ]
        ).to_dicts()
    ]

    valid_demand = validated.filter(pl.col("is_valid_observation"))["demand_mw"]
    missing_count = int(validated.filter(pl.col("exclusion_reason") == EXCLUSION_MISSING).height)
    non_pos_count = int(
        validated.filter(pl.col("exclusion_reason") == EXCLUSION_NON_POSITIVE).height
    )
    exceed_count = int(exceed_df.height)

    output_cols = [
        "utc_time_end_of_hour",
        "balancing_authority",
        "eia_region",
        "data_date",
        "hour_number",
        "local_time_end_of_hour",
        "demand_mw",
        "demand_raw_mw",
        "eia_demand_forecast_mw",
        "is_valid_observation",
        "exclusion_reason",
        "source_file",
        "last_updated",
        "last_revised",
    ]
    clean_df = validated.select(output_cols)

    source_manifest = {
        "schema_version": SCHEMA_VERSION,
        "region": region,
        "eia_regions": sorted(clean_df["eia_region"].drop_nulls().unique().to_list()),
        "unit": DEFAULT_UNIT,
        "time_basis": "UTC end-of-hour timestamp (strict hourly sequence clock)",
        "local_time_preserved": True,
        "index_url": manifest.get("index_url", EIA_INDEX_URL),
        "index_sha256": manifest.get("index_sha256", ""),
        "downloaded_at_utc": manifest.get("downloaded_at_utc", ""),
        "validated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_acknowledgment": manifest.get("source_acknowledgment", EIA_ATTRIBUTION),
        "docs_url": EIA_DOCS_URL,
        "reuse_policy_url": EIA_REUSE_POLICY_URL,
        "reuse_caveat": (
            "EIA permits reuse with acknowledgment; third-party material may carry separate "
            "rights. Raw bulk CSVs stay in ignored data/raw/ and are not committed."
        ),
        "domain_bounds": {
            "min_demand_exclusive_mw": min_demand_exclusive_mw,
            "max_demand_inclusive_mw": max_demand_inclusive_mw,
            "spike_ratio_threshold": SPIKE_RATIO_THRESHOLD,
            "robust_local_median_window_hours": ROBUST_LOCAL_WINDOW_HOURS,
            "sentinel_threshold_mw": SENTINEL_DEMAND_MW,
            "borderline_diagnostic_threshold_mw": BORDERLINE_HIGH_DEMAND_MW,
            "rationale": (
                "Dual non-imputing screening rule: (1) explicit 0 < Demand (MW) <= 200,000 "
                "domain bound (vs 56,260-155,276 MW normal range and 154,484 MW max EIA forecast); "
                "(2) cluster-aware consistency rule flagging demand > 1.5x EIA Demand Forecast "
                "AND > 1.5x centered 13-hour rolling median (immune to multi-hour corruption runs "
                "such as the 3 consecutive 2021-10-19 sentinel-scale rows). On the 2019-2024 PJM "
                "archive both rules independently identify the exact same 9 anomalous rows "
                "(6 isolated 2019-2020 spikes from 215,682-417,669 MW plus 3 consecutive 2021 "
                "sentinel-scale rows from 431,044,000-2,147,480,000 MW) without imputation."
            ),
        },
        "quality": {
            "total_rows": int(clean_df.height),
            "valid_rows": int(valid_demand.len()),
            "total_excluded_rows": missing_count + non_pos_count + exceed_count,
            "raw_missing_demand_count": missing_count,
            "non_positive_demand_count": non_pos_count,
            "domain_bound_excluded_count": exceed_count,
            "cluster_consistency_excluded_count": int(cluster_flag_df.height),
            "sentinel_scale_gt_1m_mw_count": int(sentinel_df.height),
            "upper_bound_200k_to_1m_mw_count": int(exceed_count - sentinel_df.height),
            "unparseable_utc_count": 0,
            "duplicate_utc_count": 0,
            "utc_gap_event_count": int(gap_df.height),
            "missing_utc_interval_count": missing_interval_count,
            "gap_examples": gap_examples,
            "was_unsorted": was_unsorted,
            "repeated_local_time_count": int(local_dups.height),
            "repeated_local_time_examples": [
                {"local_time_end_of_hour": r["local_time_end_of_hour"], "count": int(r["len"])}
                for r in local_dups.head(MAX_EXAMPLE_ROWS).to_dicts()
            ],
            "hour_number_25_count": hour_25_rows,
            "observed_utc_min": _format_utc_iso(clean_df["utc_time_end_of_hour"].min()),
            "observed_utc_max": _format_utc_iso(clean_df["utc_time_end_of_hour"].max()),
            "raw_demand_min_mw": (
                float(clean_df["demand_raw_mw"].min())
                if clean_df["demand_raw_mw"].drop_nulls().len() > 0
                else None
            ),
            "raw_demand_max_mw": (
                float(clean_df["demand_raw_mw"].max())
                if clean_df["demand_raw_mw"].drop_nulls().len() > 0
                else None
            ),
            "valid_demand_min_mw": float(valid_demand.min()) if valid_demand.len() > 0 else None,
            "valid_demand_max_mw": float(valid_demand.max()) if valid_demand.len() > 0 else None,
            "missing_eia_forecast_count": int(clean_df["eia_demand_forecast_mw"].null_count()),
            "missingness_policy": (
                "No interpolation or synthetic backfill is applied. Invalid/missing observations "
                "have demand_mw set to null and affected origin/target windows are explicitly "
                "excluded and counted during feature generation and evaluation."
            ),
            "domain_excluded_rows": domain_excluded_rows,
            "borderline_retained_rows_gt_170k_mw": borderline_rows,
        },
        "file_count": len(file_records),
        "files": file_records,
    }
    return clean_df, source_manifest


def build_source_manifest(
    raw_dir: Path,
    *,
    region: str = DEFAULT_REGION,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Convenience helper to validate cached data and return its source manifest."""
    _, manifest = load_and_validate_cached_pjm(raw_dir, region=region, verify_hashes=verify_hashes)
    return manifest
