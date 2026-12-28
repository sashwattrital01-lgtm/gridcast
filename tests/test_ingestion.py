"""Unit and integration tests for EIA-930 ingestion, integrity checks, and anomaly handling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from gridcast.config import DATA_RAW_DIR, EIA_INDEX_FILENAME, EIA_INTAKE_MANIFEST_NAME
from gridcast.ingestion.eia930 import (
    DataQualityError,
    SourceIntegrityError,
    SourceUnavailableError,
    download_eia930_balance_files,
    load_and_validate_cached_pjm,
    load_eia_index,
    verify_cached_manifest,
)

HEADER = (
    "Balancing Authority,Data Date,Hour Number,Local Time at End of Hour,"
    "UTC Time at End of Hour,Demand Forecast (MW),Demand (MW),"
    "Demand (MW) (Imputed),Demand (MW) (Adjusted),Region"
)


def _write_fixture_cache(
    raw_dir: Path,
    csv_rows: list[str],
    *,
    filename: str = "EIA930_BALANCE_2021_Jul_Dec.csv",
) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    index_text = (
        '"#SURVEY","FILENAME","CONTENT_FILENAME","DESCRIPTION",'
        '"YEAR","PERIOD","MONTHS","LAST_UPDATED","LAST_REVISED"\n'
        f"EIA-930 OC,{filename},{filename},BALANCE,2021,2,Jul_Dec,"
        "12/27/2026 10:42:50.000000,12/27/2026 10:42:50.000\n"
    )
    index_path = raw_dir / EIA_INDEX_FILENAME
    index_path.write_text(index_text, encoding="utf-8")

    csv_path = raw_dir / filename
    csv_bytes = ("\n".join([HEADER, *csv_rows]) + "\n").encode("utf-8")
    csv_path.write_bytes(csv_bytes)

    manifest = {
        "index_url": "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_File_List_Meta.csv",
        "index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        "downloaded_at_utc": "2026-12-28T09:00:00Z",
        "source_acknowledgment": "EIA test fixture",
        "periods": [
            {
                "file": filename,
                "url": f"https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/{filename}",
                "year": "2021",
                "period": "2",
                "months": "Jul_Dec",
                "last_updated": "12/27/2026 10:42:50.000000",
                "last_revised": "12/27/2026 10:42:50.000",
                "size_bytes": len(csv_bytes),
                "sha256": hashlib.sha256(csv_bytes).hexdigest(),
                "rows_all": len(csv_rows),
                "pjm_rows": len(csv_rows),
                "pjm_missing_demand": 0,
                "first_data_date": "10/18/2021",
                "last_data_date": "10/19/2021",
            }
        ],
    }
    manifest_path = raw_dir / EIA_INTAKE_MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return csv_path


def test_load_eia_index_rejects_missing_columns(tmp_path: Path) -> None:
    bad_idx = tmp_path / "bad_index.csv"
    bad_idx.write_text("COL_A,COL_B\n1,2\n", encoding="utf-8")
    with pytest.raises(SourceIntegrityError, match="missing required columns"):
        load_eia_index(bad_idx)


def test_download_with_mock_transport_and_atomic_failure_safety(tmp_path: Path) -> None:
    filename = "EIA930_BALANCE_2024_Jul_Dec.csv"
    index_body = (
        '"#SURVEY","FILENAME","CONTENT_FILENAME","DESCRIPTION","YEAR","PERIOD","MONTHS","LAST_UPDATED","LAST_REVISED"\n'
        f"EIA-930 OC,{filename},{filename},BALANCE,2024,2,Jul_Dec,12/27/2026,12/27/2026\n"
    )
    csv_body = (
        f"{HEADER}\n"
        "PJM,07/01/2024,1,07/01/2024 1:00:00 AM,07/01/2024 5:00:00 AM,90000,90500,,,MIDA\n"
    )

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(EIA_INDEX_FILENAME):
            return httpx.Response(200, text=index_body)
        if request.url.path.endswith(filename):
            return httpx.Response(200, text=csv_body)
        return httpx.Response(404)

    manifest = download_eia930_balance_files(
        tmp_path,
        years=(2024,),
        transport=httpx.MockTransport(ok_handler),
    )
    assert len(manifest["periods"]) == 1
    assert manifest["periods"][0]["pjm_rows"] == 1
    target_csv = tmp_path / filename
    original_bytes = target_csv.read_bytes()

    # Subsequent failing download must raise and leave the verified cache untouched
    def fail_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(EIA_INDEX_FILENAME):
            return httpx.Response(200, text=index_body)
        return httpx.Response(503)

    with pytest.raises(SourceUnavailableError, match="Failed downloading"):
        download_eia930_balance_files(
            tmp_path,
            years=(2024,),
            max_retries=1,
            transport=httpx.MockTransport(fail_handler),
        )
    assert target_csv.read_bytes() == original_bytes


def test_verify_manifest_detects_corruption_and_missing_files(tmp_path: Path) -> None:
    csv_path = _write_fixture_cache(
        tmp_path,
        ["PJM,10/18/2021,22,10/18/2021 10:00:00 PM,10/19/2021 2:00:00 AM,75000,74000,,,MIDA"],
    )
    verify_cached_manifest(tmp_path)  # passes cleanly

    # Tamper with byte content keeping same length -> SHA mismatch
    original = csv_path.read_bytes()
    csv_path.write_bytes(original.replace(b"74000", b"74001"))
    with pytest.raises(SourceIntegrityError, match="SHA-256 mismatch"):
        verify_cached_manifest(tmp_path)

    # Delete file -> unavailable
    csv_path.unlink()
    with pytest.raises(SourceUnavailableError, match="Missing cached EIA CSV"):
        verify_cached_manifest(tmp_path)


def test_validation_flags_sentinel_and_isolated_spikes_without_imputing(tmp_path: Path) -> None:
    rows = [
        "PJM,10/18/2021,22,10/18/2021 10:00:00 PM,10/19/2021 2:00:00 AM,75000,74500,,,MIDA",
        "PJM,10/18/2021,23,10/18/2021 11:00:00 PM,10/19/2021 3:00:00 AM,"
        "73530,1527760000,73530,73530,MIDA",
        "PJM,10/18/2021,24,10/19/2021 12:00:00 AM,10/19/2021 4:00:00 AM,"
        "70134,2147480000,70134,70134,MIDA",
        "PJM,10/19/2021,1,10/19/2021 1:00:00 AM,10/19/2021 5:00:00 AM,"
        "67665,431044000,67665,67665,MIDA",
        "PJM,10/19/2021,2,10/19/2021 2:00:00 AM,10/19/2021 6:00:00 AM,"
        "66000,417669,66000,66000,MIDA",
        "PJM,10/19/2021,3,10/19/2021 3:00:00 AM,10/19/2021 7:00:00 AM,65000,,,,MIDA",
        "PJM,10/19/2021,4,10/19/2021 4:00:00 AM,10/19/2021 8:00:00 AM,64000,0,,,MIDA",
        "PJM,10/19/2021,6,10/19/2021 6:00:00 AM,10/19/2021 10:00:00 AM,68000,68200,,,MIDA",
    ]
    _write_fixture_cache(tmp_path, rows)
    df, manifest = load_and_validate_cached_pjm(tmp_path)

    q = manifest["quality"]
    assert q["total_rows"] == 8
    assert q["valid_rows"] == 2
    assert q["raw_missing_demand_count"] == 1
    assert q["non_positive_demand_count"] == 1
    assert q["domain_bound_excluded_count"] == 4
    assert q["sentinel_scale_gt_1m_mw_count"] == 3
    assert q["upper_bound_200k_to_1m_mw_count"] == 1
    assert q["utc_gap_event_count"] == 1
    assert q["missing_utc_interval_count"] == 1

    # Raw values preserved, validated demand_mw is null (no imputation)
    flagged = df.filter(df["exclusion_reason"] == "exceeds_max_domain_mw")
    assert flagged.height == 4
    assert flagged["demand_mw"].null_count() == 4
    assert max(flagged["demand_raw_mw"].to_list()) == 2_147_480_000.0
    assert manifest["quality"]["domain_excluded_rows"][1]["ratio_to_forecast"] > 30_000
    assert manifest["quality"]["domain_excluded_rows"][3]["prev_hour_raw_mw"] == 431_044_000.0


def test_validation_rejects_duplicate_and_unparseable_utc_and_non_numeric(tmp_path: Path) -> None:
    _write_fixture_cache(
        tmp_path,
        [
            "PJM,10/18/2021,22,10/18/2021 10:00:00 PM,10/19/2021 2:00:00 AM,75000,74500,,,MIDA",
            "PJM,10/18/2021,22,10/18/2021 10:00:00 PM,10/19/2021 2:00:00 AM,75000,74600,,,MIDA",
        ],
    )
    with pytest.raises(DataQualityError, match="duplicate UTC"):
        load_and_validate_cached_pjm(tmp_path)

    _write_fixture_cache(
        tmp_path,
        ["PJM,10/18/2021,22,10/18/2021 10:00:00 PM,NOT_A_TIMESTAMP,75000,74500,,,MIDA"],
    )
    with pytest.raises(DataQualityError, match="unparseable UTC"):
        load_and_validate_cached_pjm(tmp_path)

    _write_fixture_cache(
        tmp_path,
        ["PJM,10/18/2021,22,10/18/2021 10:00:00 PM,10/19/2021 2:00:00 AM,75000,BAD_NUM,,,MIDA"],
    )
    with pytest.raises(DataQualityError, match="non-numeric Demand"):
        load_and_validate_cached_pjm(tmp_path)


def test_validation_sorts_input_and_audits_dst_fallback(tmp_path: Path) -> None:
    rows = [
        "PJM,11/07/2021,3,11/07/2021 2:00:00 AM,11/07/2021 7:00:00 AM,70000,70100,,,MIDA",
        "PJM,11/07/2021,2,11/07/2021 1:00:00 AM,11/07/2021 6:00:00 AM,71000,71100,,,MIDA",
        "PJM,11/07/2021,1,11/07/2021 1:00:00 AM,11/07/2021 5:00:00 AM,72000,72100,,,MIDA",
    ]
    _write_fixture_cache(tmp_path, rows)
    df, manifest = load_and_validate_cached_pjm(tmp_path)
    assert manifest["quality"]["was_unsorted"] is True
    assert manifest["quality"]["repeated_local_time_count"] == 1
    assert manifest["quality"]["utc_gap_event_count"] == 0
    assert df["utc_time_end_of_hour"].is_sorted()


def test_cluster_aware_screening_flags_consecutive_sub_200k_spike_run(tmp_path: Path) -> None:
    """Three consecutive 140k MW spikes amid 70k MW normal load/forecast are all flagged."""
    rows = []
    for hour_idx in range(12):
        # 2021-10-19 UTC hours 00..11
        h_num = hour_idx + 1
        am_pm = "AM" if hour_idx < 12 else "PM"
        hr_12 = 12 if hour_idx == 0 else hour_idx
        utc_str = f"10/19/2021 {hr_12}:00:00 {am_pm}"
        demand = 140_000 if hour_idx in (4, 5, 6) else 70_000
        rows.append(f"PJM,10/19/2021,{h_num},{utc_str},{utc_str},70000,{demand},,,MIDA")
    _write_fixture_cache(tmp_path, rows)
    df, manifest = load_and_validate_cached_pjm(tmp_path)
    q = manifest["quality"]
    assert q["cluster_consistency_excluded_count"] == 3
    assert q["domain_bound_excluded_count"] == 3
    assert q["valid_rows"] == 9
    flagged = df.filter(df["exclusion_reason"] == "implausible_spike_vs_forecast_and_local_median")
    assert flagged.height == 3
    assert flagged["demand_mw"].null_count() == 3


@pytest.mark.skipif(
    not (DATA_RAW_DIR / EIA_INTAKE_MANIFEST_NAME).exists(),
    reason="Ignored local EIA-930 cache not present in clean checkout",
)
def test_real_local_eia_cache_audit_contract() -> None:
    df, manifest = load_and_validate_cached_pjm(DATA_RAW_DIR, verify_hashes=True)
    q = manifest["quality"]
    assert df.height == 52_608
    assert q["total_rows"] == 52_608
    assert q["raw_missing_demand_count"] == 142
    assert q["non_positive_demand_count"] == 0
    assert q["domain_bound_excluded_count"] == 9
    assert q["sentinel_scale_gt_1m_mw_count"] == 3
    assert q["upper_bound_200k_to_1m_mw_count"] == 6
    assert q["valid_rows"] == 52_457
    assert q["duplicate_utc_count"] == 0
    assert q["utc_gap_event_count"] == 0
    assert q["repeated_local_time_count"] == 6
    assert q["hour_number_25_count"] == 6
    assert q["valid_demand_min_mw"] == 56_260.0
    assert q["valid_demand_max_mw"] <= 200_000.0
    expected_excluded_ts = {
        "2019-12-11T20:00:00+00:00",
        "2020-04-10T04:00:00+00:00",
        "2020-07-13T23:00:00+00:00",
        "2020-07-24T16:00:00+00:00",
        "2020-07-27T22:00:00+00:00",
        "2020-09-03T21:00:00+00:00",
        "2021-10-19T03:00:00+00:00",
        "2021-10-19T04:00:00+00:00",
        "2021-10-19T05:00:00+00:00",
    }
    actual_excluded_ts = {r["utc_time_end_of_hour"] for r in q["domain_excluded_rows"]}
    assert actual_excluded_ts == expected_excluded_ts
    flagged_df = df.filter(
        df["exclusion_reason"].is_in(
            ["exceeds_max_domain_mw", "implausible_spike_vs_forecast_and_local_median"]
        )
    )
    assert flagged_df.height == 9
    assert flagged_df["demand_mw"].null_count() == 9
    assert all("eia_demand_imputed_mw" not in r for r in q["domain_excluded_rows"])
