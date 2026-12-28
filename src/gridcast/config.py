"""Central configuration and source constants for GridCast."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW_DIR = PACKAGE_ROOT / "data" / "raw"
ARTIFACTS_DIR = PACKAGE_ROOT / "artifacts"

EIA_BASE_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/"
EIA_INDEX_FILENAME = "EIA930_File_List_Meta.csv"
EIA_INDEX_URL = f"{EIA_BASE_URL}{EIA_INDEX_FILENAME}"
EIA_INTAKE_MANIFEST_NAME = "eia930_intake_manifest.json"

EIA_DOCS_URL = "https://www.eia.gov/electricity/gridmonitor/about"
EIA_REUSE_POLICY_URL = "https://www.eia.gov/about/copyrights_reuse.php"
EIA_ATTRIBUTION = (
    "U.S. Energy Information Administration (EIA), Form EIA-930 Hourly Electric Grid Monitor "
    "(six-month bulk BALANCE CSV files). Reuse permitted with acknowledgment; review EIA reuse "
    "guidance for any third-party source exceptions before publishing derived artifacts."
)

DEFAULT_REGION = "PJM"
SUPPORTED_REGIONS = ("PJM",)
DEFAULT_UNIT = "MW"
DEFAULT_YEARS = (2019, 2020, 2021, 2022, 2023, 2024)

MIN_HORIZON_HOURS = 1
MAX_HORIZON_HOURS = 48
DEFAULT_HORIZON_HOURS = 24
DEFAULT_HISTORY_HOURS = 168

# Required columns in EIA-930 bulk BALANCE CSV files
REQUIRED_EIA_COLUMNS = (
    "Balancing Authority",
    "Data Date",
    "Hour Number",
    "Local Time at End of Hour",
    "UTC Time at End of Hour",
    "Demand Forecast (MW)",
    "Demand (MW)",
)
OPTIONAL_EIA_COLUMNS = ("Region",)

# Explicit domain validity bounds for PJM balancing-authority hourly Demand (MW).
# Observed 2019-2024 normal range is 56,260-155,276 MW (max EIA forecast 154,484 MW);
# 200,000 MW provides ~29% headroom while rejecting sentinel-scale (up to 2.15e9 MW)
# and 215k-418k MW source corruption rows without fabricating/imputing values.
MIN_VALID_DEMAND_MW = 0.0
MAX_VALID_DEMAND_MW = 200_000.0
SENTINEL_DEMAND_MW = 1_000_000.0
BORDERLINE_HIGH_DEMAND_MW = 170_000.0

# Default chronological split boundaries (UTC end-of-hour timestamps, inclusive)
TRAIN_START_UTC = "2019-01-01T00:00:00+00:00"
TRAIN_END_UTC = "2022-12-31T23:00:00+00:00"
VAL_START_UTC = "2023-01-01T00:00:00+00:00"
VAL_END_UTC = "2023-12-31T23:00:00+00:00"
TEST_START_UTC = "2024-01-01T00:00:00+00:00"
TEST_END_UTC = "2024-12-31T23:00:00+00:00"

# Artifact filenames
OBSERVATIONS_PARQUET = "observations.parquet"
SOURCE_MANIFEST_JSON = "source_manifest.json"
EDA_SUMMARY_JSON = "eda_summary.json"
MODEL_JOBLIB = "model_bundle.joblib"
METRICS_JSON = "metrics.json"
BACKTEST_PREDICTIONS_PARQUET = "backtest_predictions.parquet"
BACKTEST_PREDICTIONS_CSV = "backtest_predictions.csv"
ARTIFACT_CHECKSUMS_JSON = "checksums.json"

SCHEMA_VERSION = "1.0.0"
FEATURE_VERSION = "1.0.0"
MODEL_VERSION_PREFIX = "gridcast-eia930-pjm"


@dataclass(frozen=True)
class SplitConfig:
    """Chronological UTC boundaries for train, validation, and test splits."""

    train_start: str = TRAIN_START_UTC
    train_end: str = TRAIN_END_UTC
    val_start: str = VAL_START_UTC
    val_end: str = VAL_END_UTC
    test_start: str = TEST_START_UTC
    test_end: str = TEST_END_UTC
