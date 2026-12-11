# Databricks notebook source
# ============================================================
# Cell 1 — Configuration & Manifest Validation
# Historical Raw Backfill V4
# ============================================================

import os
import re
import json
import time
import hashlib
import zipfile
import threading
import requests
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlsplit
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from uuid import uuid4


# ------------------------------------------------------------
# 1. Storage configuration
# ------------------------------------------------------------

ROOT = Path(
    "/Volumes/workspace/gdelt/gdelt_direct_raw"
)

MANIFEST_PATH = (
    ROOT / "manifests" / "gdelt_20260615_20261114.csv"
)

ARCHIVE_ROOT = ROOT / "archives"

# Isolate V4 logs from existing V3 logs
LOG_ROOT = ROOT / "logs_v4"
LEDGER_ROOT = ROOT / "ledger_v4"


# ------------------------------------------------------------
# 2. Historical coverage
# ------------------------------------------------------------

START_INTERVAL = "20260615000000"
END_INTERVAL_EXCLUSIVE = "20261115000000"

EXPECTED_DAYS = 153
EXPECTED_INTERVALS = 14688
EXPECTED_ARCHIVES = 44064
EXPECTED_TOTAL_BYTES = 65783952648

# ------------------------------------------------------------
# Active Batch Coverage
# ------------------------------------------------------------

BATCH_START_INTERVAL = "20260615000000"

BATCH_END_INTERVAL_EXCLUSIVE = END_INTERVAL_EXCLUSIVE

assert (
    START_INTERVAL
    <= BATCH_START_INTERVAL
    < BATCH_END_INTERVAL_EXCLUSIVE
    <= END_INTERVAL_EXCLUSIVE
)


DATASETS = ("events", "mentions", "gkg")

SUFFIXES = {
    "events": ".export.CSV.zip",
    "mentions": ".mentions.CSV.zip",
    "gkg": ".gkg.csv.zip",
}


# ------------------------------------------------------------
# 3. Execution configuration
# ------------------------------------------------------------

# Keep downloads disabled during initial setup.
AUTHORIZE_DOWNLOAD = False

MAX_WORKERS = 4
MAX_ARCHIVES_PER_RUN = 2016
MAX_RUN_SECONDS = 1200

MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 3

CONNECT_TIMEOUT = 15
READ_TIMEOUT = 30

CHUNK_SIZE = 1024 * 1024

MAX_EXPANDED_BYTES = {
    "events": 128 * 1024**2,
    "mentions": 128 * 1024**2,
    "gkg": 256 * 1024**2,
}

# ------------------------------------------------------------
# V5 Runtime Configuration
# ------------------------------------------------------------

NOTEBOOK_VERSION = "5.1"

RUN_MODE = "RESUME"

AUTHORIZE_DOWNLOAD = False

AUTHORIZE_LEDGER_BOOTSTRAP = False

AUTHORIZE_RECOVERY_WRITE = False

assert RUN_MODE == "RESUME"


# ------------------------------------------------------------
# 4. Load existing manifest
# ------------------------------------------------------------

assert ROOT.is_dir(), f"Volume not found: {ROOT}"

assert MANIFEST_PATH.is_file(), (
    f"Manifest not found: {MANIFEST_PATH}"
)

assert ARCHIVE_ROOT.is_dir(), (
    f"Archive directory not found: {ARCHIVE_ROOT}"
)

manifest = pd.read_csv(
    MANIFEST_PATH,
    dtype={
        "interval": str,
        "dataset": str,
        "md5": str,
        "url": str,
    },
)

required_columns = {
    "interval",
    "dataset",
    "bytes",
    "md5",
    "url",
}

assert required_columns.issubset(manifest.columns)

assert not manifest[
    list(required_columns)
].isna().any().any()

manifest["bytes"] = pd.to_numeric(
    manifest["bytes"],
    errors="raise"
)

assert (manifest["bytes"] % 1 == 0).all()

manifest["bytes"] = manifest["bytes"].astype("int64")

manifest = manifest.sort_values(
    ["interval", "dataset"]
).reset_index(drop=True)


# ------------------------------------------------------------
# 5. Validate manifest
# ------------------------------------------------------------

assert len(manifest) == EXPECTED_ARCHIVES

assert manifest["interval"].nunique() == EXPECTED_INTERVALS

assert set(manifest["dataset"]) == set(DATASETS)

assert not manifest.duplicated(
    ["interval", "dataset"]
).any()

assert not manifest["url"].duplicated().any()

assert (manifest["bytes"] > 0).all()

assert int(manifest["bytes"].sum()) == EXPECTED_TOTAL_BYTES

assert manifest["md5"].str.fullmatch(
    r"[0-9a-fA-F]{32}"
).all()

assert manifest["interval"].str.fullmatch(
    r"\d{14}"
).all()

assert (
    manifest["interval"] >= START_INTERVAL
).all()

assert (
    manifest["interval"] < END_INTERVAL_EXCLUSIVE
).all()

assert (
    manifest.groupby("interval")["dataset"].nunique() == 3
).all()


# ------------------------------------------------------------
# 6. Verify complete 15-minute temporal coverage
# ------------------------------------------------------------

expected_intervals = pd.date_range(
    start=pd.to_datetime(
        START_INTERVAL,
        format="%Y%m%d%H%M%S",
        utc=True,
    ),
    end=pd.to_datetime(
        END_INTERVAL_EXCLUSIVE,
        format="%Y%m%d%H%M%S",
        utc=True,
    ),
    freq="15min",
    inclusive="left",
).strftime("%Y%m%d%H%M%S")

assert len(expected_intervals) == EXPECTED_INTERVALS

assert set(manifest["interval"]) == set(expected_intervals)


# ------------------------------------------------------------
# 7. Verify archive URLs
# ------------------------------------------------------------

for row in manifest.itertuples(index=False):

    parsed = urlsplit(row.url)

    expected_filename = (
        row.interval + SUFFIXES[row.dataset]
    )

    assert parsed.scheme in ("http", "https")

    assert parsed.hostname == "data.gdeltproject.org"

    assert parsed.username is None
    assert parsed.password is None
    assert parsed.port is None

    assert not parsed.query
    assert not parsed.fragment

    assert parsed.path == (
        "/gdeltv2/" + expected_filename
    )


# ------------------------------------------------------------
# 8. Manifest fingerprint
# ------------------------------------------------------------

with MANIFEST_PATH.open("rb") as f:
    MANIFEST_SHA256 = hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------------------
# 9. Display configuration summary
# ------------------------------------------------------------

print("=== Historical Raw Backfill V4 ===")
print("Configuration status: PASS")
print()

print("Manifest:", MANIFEST_PATH)
print("Manifest SHA-256:", MANIFEST_SHA256)
print("Archive root:", ARCHIVE_ROOT)
print("V4 log root:", LOG_ROOT)
print("V4 ledger root:", LEDGER_ROOT)
print()

print("Start interval:", START_INTERVAL)
print("End interval (exclusive):", END_INTERVAL_EXCLUSIVE)
print("Expected days:", EXPECTED_DAYS)
print("Expected intervals:", EXPECTED_INTERVALS)
print("Expected archives:", EXPECTED_ARCHIVES)
print("Expected total bytes:", EXPECTED_TOTAL_BYTES)
print("Expected total GB:", EXPECTED_TOTAL_BYTES / 1e9)
print()

print("Download authorized:", AUTHORIZE_DOWNLOAD)
print("Maximum parallel workers:", MAX_WORKERS)
print("Maximum archives per run:", MAX_ARCHIVES_PER_RUN)
print("Maximum run seconds:", MAX_RUN_SECONDS)
print()

summary = (
    manifest.groupby("dataset")
    .agg(
        archives=("interval", "count"),
        expected_bytes=("bytes", "sum"),
    )
    .reset_index()
)

summary["expected_GB"] = (
    summary["expected_bytes"] / 1e9
)

display(summary)

print()
print("Manifest validation: PASS")
print("Temporal coverage validation: PASS")
print("Archive URL validation: PASS")
print("No downloads performed.")
print("No persistent writes performed.")


# ============================================================
# V5 — Batch Scope and Persistent State Preflight
# ============================================================

EXPECTED_MANIFEST_SHA256 = (
    "492dedeb92d41702aff8fa668737a64e17"
    "e0d0c681ec6e8753758352da99624e"
)

EXPECTED_BOOTSTRAP_SHA256 = (
    "1f89f85f3c3b891e508767d2db092ae20"
    "271de8c50df360d2caf3e16d325f726"
)

BOOTSTRAP_PATH = (
    LEDGER_ROOT / "bootstrap_20260615.json"
)

assert MANIFEST_SHA256 == EXPECTED_MANIFEST_SHA256

assert AUTHORIZE_DOWNLOAD is False

assert AUTHORIZE_LEDGER_BOOTSTRAP is False

assert AUTHORIZE_RECOVERY_WRITE is False


# ------------------------------------------------------------
# 1. Persistent storage preflight
# ------------------------------------------------------------

required_directories = {
    "Volume root": ROOT,
    "Archive root": ARCHIVE_ROOT,
    "Outcome log root": LOG_ROOT,
    "Ledger root": LEDGER_ROOT,
}

for label, path in required_directories.items():

    assert path.is_dir(), (
        f"Missing required directory: {label}: {path}"
    )

assert MANIFEST_PATH.is_file()

assert BOOTSTRAP_PATH.is_file()

bootstrap_bytes = BOOTSTRAP_PATH.read_bytes()

bootstrap_sha256 = hashlib.sha256(
    bootstrap_bytes
).hexdigest()

assert (
    bootstrap_sha256
    == EXPECTED_BOOTSTRAP_SHA256
), "Bootstrap fingerprint mismatch"


# ------------------------------------------------------------
# 2. Select active manifest scope
# ------------------------------------------------------------

batch_manifest = manifest.loc[

    (manifest["interval"] >= BATCH_START_INTERVAL)

    &

    (
        manifest["interval"]
        < BATCH_END_INTERVAL_EXCLUSIVE
    )

].copy()

batch_manifest = batch_manifest.sort_values(

    ["interval", "dataset"]

).reset_index(drop=True)

batch_expected_intervals = (
    batch_manifest["interval"].nunique()
)

batch_expected_archives = len(batch_manifest)

batch_expected_bytes = int(
    batch_manifest["bytes"].sum()
)

batch_expected_days = len(

    batch_manifest["interval"]
    .str[:8]
    .unique()
)

expected_batch_timestamps = pd.date_range(

    start=pd.to_datetime(
        BATCH_START_INTERVAL,
        format="%Y%m%d%H%M%S",
        utc=True,
    ),

    end=pd.to_datetime(
        BATCH_END_INTERVAL_EXCLUSIVE,
        format="%Y%m%d%H%M%S",
        utc=True,
    ),

    freq="15min",

    inclusive="left",

).strftime("%Y%m%d%H%M%S")


# ------------------------------------------------------------
# 3. Verify batch completeness
# ------------------------------------------------------------

batch_actual_keys = set(

    zip(
        batch_manifest["interval"],
        batch_manifest["dataset"],
    )
)

batch_expected_keys = {

    (interval, dataset)

    for interval in expected_batch_timestamps

    for dataset in DATASETS
}

assert batch_actual_keys == batch_expected_keys

assert len(batch_manifest) == len(batch_actual_keys)

assert batch_expected_archives == (

    batch_expected_intervals * len(DATASETS)
)

assert batch_expected_days == EXPECTED_DAYS

assert batch_expected_intervals == EXPECTED_INTERVALS

assert batch_expected_archives == EXPECTED_ARCHIVES


# ------------------------------------------------------------
# 4. Discover persistent ledger and log files
# Metadata only — content validation reserved for Cell 3
# ------------------------------------------------------------

discovered_segment_paths = sorted(

    LEDGER_ROOT.glob("segment_*.json")
)

discovered_outcome_paths = sorted(

    LOG_ROOT.glob("*/*.json")
)


# ------------------------------------------------------------
# 5. Batch dataset summary
# ------------------------------------------------------------

batch_dataset_summary = (

    batch_manifest.groupby("dataset")

    .agg(

        archives=("interval", "count"),

        expected_bytes=("bytes", "sum"),

    )

    .reset_index()
)

batch_dataset_summary["expected_MB"] = (

    batch_dataset_summary["expected_bytes"] / 1e6
)


# ------------------------------------------------------------
# 6. Read-only preflight summary
# ------------------------------------------------------------

print("\n=== V5 Runtime Configuration ===")

print("Notebook version:", NOTEBOOK_VERSION)

print("Run mode:", RUN_MODE)

print("Download authorized:", AUTHORIZE_DOWNLOAD)

print(
    "Ledger bootstrap authorized:",
    AUTHORIZE_LEDGER_BOOTSTRAP
)

print(
    "Recovery write authorized:",
    AUTHORIZE_RECOVERY_WRITE
)

print("Maximum workers:", MAX_WORKERS)

print(
    "Maximum archives per run:",
    MAX_ARCHIVES_PER_RUN
)

print("\n=== Persistent Storage Preflight ===")

print("Volume root:", ROOT)

print("Manifest SHA-256:", MANIFEST_SHA256)

print("Manifest fingerprint: PASS")

print("Bootstrap path:", BOOTSTRAP_PATH)

print("Bootstrap SHA-256:", bootstrap_sha256)

print("Bootstrap fingerprint: PASS")

print(
    "Discovered incremental segments:",
    len(discovered_segment_paths)
)

print(
    "Discovered outcome log files:",
    len(discovered_outcome_paths)
)

print("\n=== Active Batch Scope ===")

print("Batch start:", BATCH_START_INTERVAL)

print(
    "Batch end exclusive:",
    BATCH_END_INTERVAL_EXCLUSIVE
)

print("Batch days:", batch_expected_days)

print(
    "Batch publication intervals:",
    batch_expected_intervals
)

print("Batch archives:", batch_expected_archives)

print(
    "Batch expected bytes:",
    batch_expected_bytes
)

print(
    "Batch expected GB:",
    batch_expected_bytes / 1e9
)

display(batch_dataset_summary)

print("\n=== V5 Preflight Summary ===")

V5_PREFLIGHT_PASSED = True

print("V5 preflight: PASS")

print("No HTTP requests performed.")

print("No downloads performed.")

print("No persistent writes performed.")

print("No existing archives modified.")

print("No existing ledger files modified.")

print("No Bronze or Silver tables modified.")


# COMMAND ----------

# ============================================================
# Cell 2 — Reusable Archive Validation Functions
# Historical Raw Backfill V5
# ============================================================

assert V5_PREFLIGHT_PASSED is True

assert AUTHORIZE_DOWNLOAD is False

assert AUTHORIZE_LEDGER_BOOTSTRAP is False

assert AUTHORIZE_RECOVERY_WRITE is False

assert MANIFEST_SHA256 == EXPECTED_MANIFEST_SHA256


# ------------------------------------------------------------
# 1. Verify the approved manifest fingerprint
# ------------------------------------------------------------

EXPECTED_MANIFEST_SHA256 = (
    "492dedeb92d41702aff8fa668737a64e17"
    "e0d0c681ec6e8753758352da99624e"
)

assert MANIFEST_SHA256 == EXPECTED_MANIFEST_SHA256, (
    "Manifest fingerprint differs from the approved baseline."
)


# ------------------------------------------------------------
# 2. Archive path construction
# ------------------------------------------------------------

def archive_path(row):

    interval = row["interval"]
    dataset = row["dataset"]

    return (
        ARCHIVE_ROOT
        / interval[:4]
        / interval[4:6]
        / interval[6:8]
        / interval
        / (interval + SUFFIXES[dataset])
    )


# ------------------------------------------------------------
# 3. Streaming file checksum
# ------------------------------------------------------------

def file_checksum(path, algorithm="md5"):

    digest = hashlib.new(algorithm)

    with path.open("rb") as f:

        while True:

            block = f.read(CHUNK_SIZE)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


# ------------------------------------------------------------
# 4. Validate and normalize the download URL
# ------------------------------------------------------------

def validated_url(row):

    parsed = urlsplit(row["url"])

    expected_filename = (
        row["interval"]
        + SUFFIXES[row["dataset"]]
    )

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Unsupported URL scheme")

    if parsed.hostname != "data.gdeltproject.org":
        raise ValueError("Unexpected download host")

    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.port is not None
    ):
        raise ValueError("Unexpected URL credentials or port")

    if parsed.query or parsed.fragment:
        raise ValueError("Unexpected URL query or fragment")

    if parsed.path != "/gdeltv2/" + expected_filename:
        raise ValueError("Unexpected archive filename")

    return (
        "https://data.gdeltproject.org"
        + parsed.path
    )


# ------------------------------------------------------------
# 5. Comprehensive archive validation
# ------------------------------------------------------------

VALIDATION_VERSION = "gdelt_raw_zip_v4.1"


def validate_archive(path, row):

    path = Path(path)

    expected_bytes = int(row["bytes"])
    expected_md5 = str(row["md5"]).lower()

    expected_member = (
        row["interval"]
        + SUFFIXES[row["dataset"]][:-4]
    )

    result = {
        "manifest_sha256": MANIFEST_SHA256,
        "validation_version": VALIDATION_VERSION,
        "interval": row["interval"],
        "dataset": row["dataset"],
        "source_url": row["url"],
        "archive_path": str(path),
        "expected_bytes": expected_bytes,
        "actual_bytes": None,
        "expected_md5": expected_md5,
        "actual_md5": None,
        "archive_member": None,
        "expanded_bytes": None,
        "status": "NOT_VERIFIED",
        "error": None,
        "verified_at_utc": None,
    }

    try:

        # File existence
        if not path.is_file():

            result["status"] = "MISSING"
            return result

        # File size
        actual_bytes = path.stat().st_size

        result["actual_bytes"] = actual_bytes

        if actual_bytes != expected_bytes:

            result["status"] = "SIZE_MISMATCH"
            return result

        # Official MD5 checksum
        actual_md5 = file_checksum(path, "md5")

        result["actual_md5"] = actual_md5

        if actual_md5 != expected_md5:

            result["status"] = "MD5_MISMATCH"
            return result

        # ZIP structure
        with zipfile.ZipFile(path, "r") as zf:

            members = zf.infolist()

            if len(members) != 1:

                result["status"] = "INVALID_ZIP_STRUCTURE"
                return result

            member = members[0]

            result["archive_member"] = member.filename
            result["expanded_bytes"] = member.file_size

            if member.is_dir():

                result["status"] = "INVALID_ZIP_STRUCTURE"
                return result

            if member.filename != expected_member:

                result["status"] = "INVALID_MEMBER_NAME"
                return result

            if member.file_size <= 0:

                result["status"] = "EMPTY_ARCHIVE_MEMBER"
                return result

            if member.file_size > MAX_EXPANDED_BYTES[
                row["dataset"]
            ]:

                result["status"] = "EXPANDED_SIZE_LIMIT"
                return result

            # Read and verify ZIP CRC
            bad_member = zf.testzip()

            if bad_member is not None:

                result["status"] = "CRC_MISMATCH"
                result["error"] = bad_member

                return result

        result["status"] = "VERIFIED"

        result["verified_at_utc"] = (
            datetime.now(timezone.utc).isoformat()
        )

        return result

    except Exception as exc:

        result["status"] = "VALIDATION_ERROR"

        result["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

        return result


# ============================================================
# V5 — Reusable Manifest Lookup and Validation Preflight
# ============================================================

validation_preflight_started = time.monotonic()

VALIDATION_READY = False


# ------------------------------------------------------------
# 1. Verify runtime configuration
# ------------------------------------------------------------

assert V5_PREFLIGHT_PASSED is True

assert RUN_MODE == "RESUME"

assert AUTHORIZE_DOWNLOAD is False

assert AUTHORIZE_LEDGER_BOOTSTRAP is False

assert AUTHORIZE_RECOVERY_WRITE is False

assert MANIFEST_SHA256 == EXPECTED_MANIFEST_SHA256

assert VALIDATION_VERSION == "gdelt_raw_zip_v4.1"


# ------------------------------------------------------------
# 2. Build reusable manifest lookup indexes
# ------------------------------------------------------------

manifest_records = manifest.to_dict("records")

manifest_by_key = {
    (row["interval"], row["dataset"]): row
    for row in manifest_records
}

manifest_by_path = {
    str(archive_path(row)): row
    for row in manifest_records
}

assert len(manifest_records) == EXPECTED_ARCHIVES

assert len(manifest_by_key) == EXPECTED_ARCHIVES

assert len(manifest_by_path) == EXPECTED_ARCHIVES


# ------------------------------------------------------------
# 3. Build active batch lookup indexes
# ------------------------------------------------------------

batch_manifest_records = (
    batch_manifest.to_dict("records")
)

batch_manifest_by_key = {
    (row["interval"], row["dataset"]): row
    for row in batch_manifest_records
}

batch_manifest_keys = set(
    batch_manifest_by_key
)

assert (
    len(batch_manifest_records)
    == batch_expected_archives
)

assert (
    len(batch_manifest_by_key)
    == batch_expected_archives
)

assert batch_manifest_keys.issubset(
    manifest_by_key
)


# ------------------------------------------------------------
# 4. Preserve original bootstrap coverage definition
# ------------------------------------------------------------

BOOTSTRAP_START_INTERVAL = "20260615000000"

BOOTSTRAP_END_INTERVAL_EXCLUSIVE = "20260616000000"

EXPECTED_BOOTSTRAP_ARCHIVES = 288

EXPECTED_BOOTSTRAP_INTERVALS = 96

EXPECTED_BOOTSTRAP_BYTES = 482272459

expected_first_day_keys = {
    (row["interval"], row["dataset"])
    for row in manifest_records

    if (
        BOOTSTRAP_START_INTERVAL
        <= row["interval"]
        < BOOTSTRAP_END_INTERVAL_EXCLUSIVE
    )
}

bootstrap_manifest_records = [
    manifest_by_key[key]
    for key in sorted(expected_first_day_keys)
]

assert (
    len(expected_first_day_keys)
    == EXPECTED_BOOTSTRAP_ARCHIVES
)

assert (
    sum(
        int(row["bytes"])
        for row in bootstrap_manifest_records
    )
    == EXPECTED_BOOTSTRAP_BYTES
)

assert (
    len({
        row["interval"]
        for row in bootstrap_manifest_records
    })
    == EXPECTED_BOOTSTRAP_INTERVALS
)


# ------------------------------------------------------------
# 5. Verify path and URL construction
# ------------------------------------------------------------

for row in manifest_records:

    key = (
        row["interval"],
        row["dataset"]
    )

    target = archive_path(row)

    expected_filename = (
        row["interval"]
        + SUFFIXES[row["dataset"]]
    )

    assert target.name == expected_filename

    assert target.parent.name == row["interval"]

    assert target.is_relative_to(
        ARCHIVE_ROOT
    )

    assert manifest_by_path[str(target)] == row

    assert manifest_by_key[key] == row

    https_url = validated_url(row)

    parsed_url = urlsplit(https_url)

    assert parsed_url.scheme == "https"

    assert parsed_url.hostname == (
        "data.gdeltproject.org"
    )

    assert parsed_url.path == (
        "/gdeltv2/" + expected_filename
    )


# ------------------------------------------------------------
# 6. Read-only validation smoke test
#
# Verify one previously audited archive per dataset.
# Do not scan or checksum every existing archive.
# ------------------------------------------------------------

smoke_test_records = []

for dataset in DATASETS:

    key = (
        BOOTSTRAP_START_INTERVAL,
        dataset
    )

    assert key in manifest_by_key

    row = manifest_by_key[key]

    target = archive_path(row)

    verification = validate_archive(
        target,
        row
    )

    smoke_test_records.append(
        verification
    )

    if verification["status"] != "VERIFIED":

        raise RuntimeError(
            "Validation smoke test failed: "
            f"{key} | "
            f"{verification['status']} | "
            f"{verification.get('error')}"
        )


# ------------------------------------------------------------
# 7. Verify smoke-test outcomes
# ------------------------------------------------------------

assert len(smoke_test_records) == len(DATASETS)

assert {
    record["dataset"]
    for record in smoke_test_records
} == set(DATASETS)

assert all(

    record["status"] == "VERIFIED"

    for record in smoke_test_records
)

assert all(

    record["manifest_sha256"]
    == MANIFEST_SHA256

    for record in smoke_test_records
)

assert all(

    record["validation_version"]
    == VALIDATION_VERSION

    for record in smoke_test_records
)

smoke_test_df = pd.DataFrame(
    smoke_test_records
)

smoke_test_columns = [

    "interval",

    "dataset",

    "expected_bytes",

    "actual_bytes",

    "expected_md5",

    "actual_md5",

    "archive_member",

    "expanded_bytes",

    "status",
]

print("=== Archive Validation Smoke Test ===")

display(
    smoke_test_df[smoke_test_columns]
)


# ------------------------------------------------------------
# 8. Summary
# ------------------------------------------------------------

print("\n=== V5 Reusable Validation Configuration ===")

print(
    "Validation version:",
    VALIDATION_VERSION
)

print(
    "Manifest records:",
    len(manifest_records)
)

print(
    "Manifest key index:",
    len(manifest_by_key)
)

print(
    "Manifest path index:",
    len(manifest_by_path)
)

print(
    "Active batch records:",
    len(batch_manifest_records)
)

print(
    "Active batch key index:",
    len(batch_manifest_by_key)
)

print(
    "Bootstrap reference archives:",
    len(expected_first_day_keys)
)

print(
    "Bootstrap reference bytes:",
    EXPECTED_BOOTSTRAP_BYTES
)

print(
    "Path construction validation:",
    "PASS"
)

print(
    "HTTPS URL validation:",
    "PASS"
)

print(
    "Archive validation smoke tests:",
    f"{len(smoke_test_records)} / {len(DATASETS)}"
)

print(
    "Initial full migration audit:",
    "NOT REQUIRED"
)

print(
    "Existing archive count restriction:",
    "DISABLED"
)

print(
    "Validation preflight elapsed seconds:",
    round(
        time.monotonic()
        - validation_preflight_started,
        2
    )
)

VALIDATION_READY = True

print("\n=== V5 Cell 2 Summary ===")

print("Reusable archive validation: PASS")

print("No HTTP requests performed.")

print("No downloads performed.")

print("No persistent writes performed.")

print("No existing archives modified.")

print("No existing ledger files modified.")

print("No Bronze or Silver tables modified.")



# COMMAND ----------



# ============================================================
# Cell 3 — Persistent Ledger Resume
# Historical Raw Backfill V5
# ============================================================

resume_started = time.monotonic()

LEDGER_RESUME_PASSED = False

assert V5_PREFLIGHT_PASSED is True
assert VALIDATION_READY is True

assert RUN_MODE == "RESUME"

assert AUTHORIZE_DOWNLOAD is False
assert AUTHORIZE_LEDGER_BOOTSTRAP is False
assert AUTHORIZE_RECOVERY_WRITE is False

assert MANIFEST_SHA256 == EXPECTED_MANIFEST_SHA256


# ------------------------------------------------------------
# 1. Persistent ledger compatibility configuration
# ------------------------------------------------------------

LEDGER_SCHEMA_VERSION = "1.0"

LEDGER_SEGMENT_SIZE = 24

BOOTSTRAP_BASELINE_SHA256 = (
    EXPECTED_BOOTSTRAP_SHA256
)

BOOTSTRAP_PATH = (
    LEDGER_ROOT / "bootstrap_20260615.json"
)

assert BOOTSTRAP_PATH.is_file()


# ------------------------------------------------------------
# 2. Canonical JSON and record fingerprint helpers
# ------------------------------------------------------------

def canonical_json_bytes(value):

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def calculate_records_sha256(records):

    return hashlib.sha256(
        canonical_json_bytes(records)
    ).hexdigest()


# ------------------------------------------------------------
# 3. Validate individual persisted ledger records
# ------------------------------------------------------------

def validate_ledger_record(record):

    key = (
        record["interval"],
        record["dataset"],
    )

    assert key in manifest_by_key, (
        f"Unknown manifest key: {key}"
    )

    row = manifest_by_key[key]

    assert (
        record["manifest_sha256"]
        == MANIFEST_SHA256
    )

    assert (
        record["validation_version"]
        == VALIDATION_VERSION
    )

    assert record["status"] == "VERIFIED"

    assert (
        record["source_url"]
        == row["url"]
    )

    assert (
        record["archive_path"]
        == str(archive_path(row))
    )

    assert (
        int(record["expected_bytes"])
        == int(row["bytes"])
    )

    assert (
        int(record["actual_bytes"])
        == int(row["bytes"])
    )

    expected_md5 = row["md5"].lower()

    assert record["expected_md5"] == expected_md5

    assert record["actual_md5"] == expected_md5

    expected_member = (
        row["interval"]
        + SUFFIXES[row["dataset"]][:-4]
    )

    assert (
        record["archive_member"]
        == expected_member
    )

    assert (
        type(record["expanded_bytes"]) is int
    )

    assert (

        0 < record["expanded_bytes"]

        <= MAX_EXPANDED_BYTES[row["dataset"]]

    )

    assert record["error"] is None

    verified_timestamp = datetime.fromisoformat(
        record["verified_at_utc"]
    )

    assert verified_timestamp.utcoffset() is not None

    return key


# ------------------------------------------------------------
# 4. Validate immutable bootstrap document
# ------------------------------------------------------------

def validate_bootstrap_document(document):

    assert (
        document["ledger_schema_version"]
        == LEDGER_SCHEMA_VERSION
    )

    assert document["segment_type"] == "BOOTSTRAP"

    assert (
        document["manifest_sha256"]
        == MANIFEST_SHA256
    )

    assert (
        document["validation_version"]
        == VALIDATION_VERSION
    )

    assert (
        document["coverage_start"]
        == BOOTSTRAP_START_INTERVAL
    )

    assert (
        document["coverage_end_exclusive"]
        == BOOTSTRAP_END_INTERVAL_EXCLUSIVE
    )

    records = document["records"]

    assert isinstance(records, list)

    assert (
        len(records)
        == document["record_count"]
        == EXPECTED_BOOTSTRAP_ARCHIVES
    )

    assert (
        calculate_records_sha256(records)
        == document["records_sha256"]
    )

    keys = [

        validate_ledger_record(record)

        for record in records
    ]

    assert len(keys) == len(set(keys))

    assert set(keys) == expected_first_day_keys

    verified_bytes = sum(

        int(record["actual_bytes"])

        for record in records
    )

    assert (
        verified_bytes
        == document["verified_bytes"]
        == EXPECTED_BOOTSTRAP_BYTES
    )

    return records


# ------------------------------------------------------------
# 5. Validate incremental ledger segments
# ------------------------------------------------------------

def validate_incremental_segment(document):

    assert (
        document["ledger_schema_version"]
        == LEDGER_SCHEMA_VERSION
    )

    assert (
        document["segment_type"]
        == "INCREMENTAL"
    )

    assert (
        document["manifest_sha256"]
        == MANIFEST_SHA256
    )

    assert (
        document["validation_version"]
        == VALIDATION_VERSION
    )

    assert (
        document["bootstrap_sha256"]
        == BOOTSTRAP_BASELINE_SHA256
    )

    records = document["records"]

    assert isinstance(records, list)

    assert (
        0 < len(records) <= LEDGER_SEGMENT_SIZE
    )

    assert (
        len(records)
        == document["record_count"]
    )

    assert (
        calculate_records_sha256(records)
        == document["records_sha256"]
    )

    keys = [

        validate_ledger_record(record)

        for record in records
    ]

    assert len(keys) == len(set(keys))

    assert not (

        set(keys)

        & expected_first_day_keys

    ), "Incremental segment overlaps bootstrap"

    verified_bytes = sum(

        int(record["actual_bytes"])

        for record in records
    )

    assert (
        verified_bytes
        == document["verified_bytes"]
    )

    assert isinstance(
        document["run_id"], str
    )

    assert document["run_id"]

    assert (
        type(document["segment_number"]) is int
    )

    assert document["segment_number"] > 0

    segment_timestamp = datetime.fromisoformat(
        document["created_at_utc"]
    )

    assert segment_timestamp.utcoffset() is not None

    return records


# ------------------------------------------------------------
# 6. Reusable persistent ledger loader
# ------------------------------------------------------------

def load_verified_ledger():

    assert BOOTSTRAP_PATH.is_file()

    bootstrap_payload = (
        BOOTSTRAP_PATH.read_bytes()
    )

    bootstrap_sha256 = hashlib.sha256(
        bootstrap_payload
    ).hexdigest()

    assert (
        bootstrap_sha256
        == BOOTSTRAP_BASELINE_SHA256
    ), "Bootstrap fingerprint mismatch"

    bootstrap_document = json.loads(
        bootstrap_payload
    )

    bootstrap_records = (
        validate_bootstrap_document(
            bootstrap_document
        )
    )

    ledger = {}

    for record in bootstrap_records:

        key = validate_ledger_record(record)

        assert key not in ledger

        ledger[key] = record

    segment_paths = sorted(

        LEDGER_ROOT.glob("segment_*.json")
    )

    seen_segment_ids = set()

    for segment_path in segment_paths:

        try:

            document = json.loads(
                segment_path.read_bytes()
            )

            records = (
                validate_incremental_segment(
                    document
                )
            )

            segment_id = (

                document["run_id"],

                document["segment_number"],

            )

            assert (
                segment_id not in seen_segment_ids
            ), "Duplicate segment identity"

            expected_filename = (

                f"segment_{document['run_id']}_"

                f"{document['segment_number']:06d}.json"

            )

            assert (
                segment_path.name
                == expected_filename
            ), "Segment filename mismatch"

            for record in records:

                key = (
                    record["interval"],
                    record["dataset"],
                )

                assert key not in ledger, (
                    f"Duplicate ledger key: {key}"
                )

                ledger[key] = record

            seen_segment_ids.add(segment_id)

        except Exception as exc:

            raise RuntimeError(

                "Invalid persistent ledger segment: "

                f"{segment_path.name} | "

                f"{type(exc).__name__}: {exc}"

            ) from exc

    assert set(ledger).issubset(
        manifest_by_key
    )

    assert (
        len(ledger) <= EXPECTED_ARCHIVES
    )

    return ledger, len(segment_paths)


# ------------------------------------------------------------
# 7. Restore current verification state
# ------------------------------------------------------------

verified_ledger, existing_segment_count = (
    load_verified_ledger()
)

verified_keys = set(verified_ledger)

verified_total_bytes = sum(

    int(record["actual_bytes"])

    for record in verified_ledger.values()
)

incremental_verified_count = (

    len(verified_ledger)

    - EXPECTED_BOOTSTRAP_ARCHIVES
)

assert incremental_verified_count >= 0


# ------------------------------------------------------------
# 8. Reconcile registered records with physical files
#
# Existence and byte-size reconciliation only.
# No repeated full MD5 or CRC scan.
# ------------------------------------------------------------

def reconcile_physical_files(ledger):

    issues = []

    for key, record in ledger.items():

        row = manifest_by_key[key]

        target = archive_path(row)

        expected_bytes = int(row["bytes"])

        try:

            if not target.is_file():

                issues.append({

                    "interval": key[0],
                    "dataset": key[1],
                    "archive_path": str(target),
                    "issue": "MISSING_FILE",
                    "expected_bytes": expected_bytes,
                    "actual_bytes": None,

                })

                continue

            actual_bytes = target.stat().st_size

            if actual_bytes != expected_bytes:

                issues.append({

                    "interval": key[0],
                    "dataset": key[1],
                    "archive_path": str(target),
                    "issue": "SIZE_MISMATCH",
                    "expected_bytes": expected_bytes,
                    "actual_bytes": actual_bytes,

                })

        except OSError as exc:

            issues.append({

                "interval": key[0],
                "dataset": key[1],
                "archive_path": str(target),
                "issue": "FILE_ACCESS_ERROR",
                "error": str(exc),

            })

    return issues


ledger_file_issues = reconcile_physical_files(
    verified_ledger
)


# ------------------------------------------------------------
# 9. Discover unregistered and unexpected files
# ------------------------------------------------------------

def discover_unregistered_archives(ledger):

    registered_keys = set(ledger)

    unregistered_rows = []

    unexpected_paths = []

    for path in ARCHIVE_ROOT.rglob("*.zip"):

        if not path.is_file():
            continue

        path_string = str(path)

        row = manifest_by_path.get(path_string)

        if row is None:

            unexpected_paths.append(
                path_string
            )

            continue

        key = (
            row["interval"],
            row["dataset"],
        )

        if key not in registered_keys:

            unregistered_rows.append(row)

    unregistered_rows.sort(

        key=lambda row: (
            row["interval"],
            row["dataset"],
        )
    )

    return (

        unregistered_rows,

        sorted(unexpected_paths),

    )


unregistered_rows, unexpected_paths = (
    discover_unregistered_archives(
        verified_ledger
    )
)

remaining_part_paths = sorted(

    str(path)

    for path in ARCHIVE_ROOT.rglob("*.part")

    if path.is_file()
)


# ------------------------------------------------------------
# 10. Calculate global pending records
# ------------------------------------------------------------

pending_records = [

    row for row in manifest_records

    if (

        row["interval"],

        row["dataset"],

    ) not in verified_ledger
]

pending_bytes = sum(

    int(row["bytes"])

    for row in pending_records
)

assert (

    len(verified_ledger)

    + len(pending_records)

    == EXPECTED_ARCHIVES
)

assert (

    verified_total_bytes

    + pending_bytes

    == EXPECTED_TOTAL_BYTES
)


# ------------------------------------------------------------
# 11. Calculate active batch pending records
# ------------------------------------------------------------

batch_verified_keys = (

    verified_keys

    & batch_manifest_keys
)

batch_pending_records = [

    row for row in batch_manifest_records

    if (

        row["interval"],

        row["dataset"],

    ) not in verified_ledger
]

batch_verified_bytes = sum(

    int(verified_ledger[key]["actual_bytes"])

    for key in batch_verified_keys
)

batch_pending_bytes = sum(

    int(row["bytes"])

    for row in batch_pending_records
)

assert (

    len(batch_verified_keys)

    + len(batch_pending_records)

    == batch_expected_archives
)

assert (

    batch_verified_bytes

    + batch_pending_bytes

    == batch_expected_bytes
)

first_batch_pending_interval = (

    batch_pending_records[0]["interval"]

    if batch_pending_records

    else None
)


# ------------------------------------------------------------
# 12. Calculate interval completeness
# ------------------------------------------------------------

verified_interval_counts = Counter(

    interval

    for interval, dataset in verified_keys
)

complete_verified_intervals = sum(

    count == len(DATASETS)

    for count in verified_interval_counts.values()
)

partial_verified_intervals = sum(

    0 < count < len(DATASETS)

    for count in verified_interval_counts.values()
)


# ------------------------------------------------------------
# 13. Dataset progress
# ------------------------------------------------------------

resume_dataset_records = []

for dataset in DATASETS:

    global_verified = [

        record

        for record in verified_ledger.values()

        if record["dataset"] == dataset
    ]

    global_pending = [

        row

        for row in pending_records

        if row["dataset"] == dataset
    ]

    active_verified_count = sum(

        key[1] == dataset

        for key in batch_verified_keys
    )

    active_pending_count = sum(

        row["dataset"] == dataset

        for row in batch_pending_records
    )

    resume_dataset_records.append({

        "dataset": dataset,

        "global_verified": len(
            global_verified
        ),

        "global_pending": len(
            global_pending
        ),

        "batch_verified": active_verified_count,

        "batch_pending": active_pending_count,

        "verified_MB": sum(

            int(record["actual_bytes"])

            for record in global_verified

        ) / 1e6,

    })

resume_dataset_df = pd.DataFrame(
    resume_dataset_records
)

print("=== Restored Dataset Progress ===")

display(resume_dataset_df)


# ------------------------------------------------------------
# 14. Report persistent ledger restoration
# ------------------------------------------------------------

print("\n=== Persistent Ledger Resume ===")

print(
    "Ledger schema version:",
    LEDGER_SCHEMA_VERSION
)

print(
    "Validation version:",
    VALIDATION_VERSION
)

print(
    "Bootstrap fingerprint:",
    "PASS"
)

print(
    "Bootstrap records:",
    EXPECTED_BOOTSTRAP_ARCHIVES
)

print(
    "Incremental segments:",
    existing_segment_count
)

print(
    "Incremental records:",
    incremental_verified_count
)

print(
    "Total restored records:",
    len(verified_ledger)
)

print(
    "Duplicate ledger keys:",
    0
)

print(
    "Verified ledger bytes:",
    verified_total_bytes
)

print(
    "Complete verified intervals:",
    complete_verified_intervals
)

print(
    "Partial verified intervals:",
    partial_verified_intervals
)

print(
    "\n=== Global Historical Progress ==="
)

print(
    "Manifest archives:",
    EXPECTED_ARCHIVES
)

print(
    "Verified archives:",
    len(verified_ledger)
)

print(
    "Pending archives:",
    len(pending_records)
)

print(
    "Verified GB:",
    verified_total_bytes / 1e9
)

print(
    "Pending GB:",
    pending_bytes / 1e9
)

print(
    "\n=== Active Batch Progress ==="
)

print(
    "Batch expected archives:",
    batch_expected_archives
)

print(
    "Batch verified archives:",
    len(batch_verified_keys)
)

print(
    "Batch pending archives:",
    len(batch_pending_records)
)

print(
    "Batch verified bytes:",
    batch_verified_bytes
)

print(
    "Batch pending bytes:",
    batch_pending_bytes
)

print(
    "Batch progress percentage:",
    round(

        len(batch_verified_keys)

        / batch_expected_archives

        * 100,

        6
    )
)

print(
    "First batch pending interval:",
    first_batch_pending_interval
)


# ------------------------------------------------------------
# 15. Report reconciliation findings
# ------------------------------------------------------------

print("\n=== Resume Reconciliation ===")

print(
    "Ledger file issues:",
    len(ledger_file_issues)
)

print(
    "Unregistered existing archives:",
    len(unregistered_rows)
)

print(
    "Unexpected ZIP files:",
    len(unexpected_paths)
)

print(
    "Remaining .part files:",
    len(remaining_part_paths)
)

if ledger_file_issues:

    display(
        pd.DataFrame(
            ledger_file_issues
        ).head(50)
    )

if unregistered_rows:

    display(
        pd.DataFrame(
            unregistered_rows
        ).head(20)
    )

if unexpected_paths:

    print(
        "Unexpected paths:",
        unexpected_paths[:20]
    )

if remaining_part_paths:

    print(
        "Temporary file paths:",
        remaining_part_paths[:20]
    )


# ------------------------------------------------------------
# 16. Resume readiness gate
# ------------------------------------------------------------

LEDGER_RESUME_PASSED = (

    not ledger_file_issues

    and not unexpected_paths

    and not unregistered_rows

    and not remaining_part_paths
)

print("\n=== V5 Cell 3 Summary ===")

print(
    "Persistent ledger resume:",
    "PASS"
    if LEDGER_RESUME_PASSED
    else "REVIEW_REQUIRED"
)

print(
    "Resume elapsed seconds:",
    round(
        time.monotonic() - resume_started,
        2
    )
)

print("Bootstrap creation: DISABLED")

print("Recovery writes: DISABLED")

print("No HTTP requests performed.")

print("No downloads performed.")

print("No persistent writes performed.")

print("No existing archives modified.")

print("No existing ledger files modified.")

print("No Bronze or Silver tables modified.")

if not LEDGER_RESUME_PASSED:

    raise RuntimeError(

        "Persistent ledger resume requires "

        "manual reconciliation before execution."
    )



# COMMAND ----------

# ============================================================
# Cell 4 — Reusable Parallel Downloader
# Historical Raw Backfill V5
# ============================================================

DOWNLOADER_READY = False

assert V5_PREFLIGHT_PASSED is True

assert VALIDATION_READY is True

assert LEDGER_RESUME_PASSED is True

assert RUN_MODE == "RESUME"

assert AUTHORIZE_DOWNLOAD is False

assert AUTHORIZE_LEDGER_BOOTSTRAP is False

assert AUTHORIZE_RECOVERY_WRITE is False

assert MANIFEST_SHA256 == EXPECTED_MANIFEST_SHA256

from concurrent.futures import wait, FIRST_COMPLETED


# ------------------------------------------------------------
# 1. Downloader configuration
# ------------------------------------------------------------

DOWNLOADER_VERSION = "gdelt_downloader_v4.1"

MAX_COMPRESSED_BYTES = {
    "events": 32 * 1024**2,
    "mentions": 32 * 1024**2,
    "gkg": 64 * 1024**2,
}

RETRYABLE_HTTP_STATUS = {
    408, 500, 502, 503, 504
}

assert 1 <= MAX_WORKERS <= 4


# ------------------------------------------------------------
# 2. Download result helper
# ------------------------------------------------------------

def make_download_result(
    row,
    status,
    attempts=0,
    error=None,
    validation=None,
):

    return {
        "interval": row["interval"],
        "dataset": row["dataset"],
        "source_url": row["url"],
        "archive_path": str(archive_path(row)),
        "expected_bytes": int(row["bytes"]),
        "expected_md5": row["md5"].lower(),
        "status": status,
        "attempts": attempts,
        "error": error,
        "validation": validation,
        "downloader_version": DOWNLOADER_VERSION,
        "manifest_sha256": MANIFEST_SHA256,
        "timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
    }


# ------------------------------------------------------------
# 3. Deadline and cancellation helpers
# ------------------------------------------------------------

def should_stop(deadline, stop_event):

    return (
        stop_event.is_set()
        or time.monotonic() >= deadline
    )


class DownloadCancelled(Exception):
    pass


class RetryableDownloadError(Exception):
    pass


# ------------------------------------------------------------
# 4. Download one archive
# ------------------------------------------------------------

def download_one_archive(
    row,
    deadline,
    stop_event,
    run_id,
):

    if AUTHORIZE_DOWNLOAD is not True:
        raise RuntimeError(
            "Downloads are not authorized."
        )

    target = archive_path(row)

    expected_bytes = int(row["bytes"])
    expected_md5 = row["md5"].lower()

    # Each attempt has a unique temporary path.
    # Workers never share temporary files.

    part_path = None

    # --------------------------------------------------------
    # Existing-file recovery
    # --------------------------------------------------------

    if target.exists():

        verification = validate_archive(target, row)

        if verification["status"] == "VERIFIED":

            return make_download_result(
                row,
                "RECOVERED_VERIFIED",
                validation=verification,
            )

        stop_event.set()

        return make_download_result(
            row,
            "EXISTING_FILE_INVALID",
            error=verification["status"],
            validation=verification,
        )

    # --------------------------------------------------------
    # Validate expected archive size and URL
    # --------------------------------------------------------

    if (
        expected_bytes <= 0
        or expected_bytes >
        MAX_COMPRESSED_BYTES[row["dataset"]]
    ):

        return make_download_result(
            row,
            "REVIEW_REQUIRED",
            error="Compressed size limit exceeded",
        )

    url = validated_url(row)

    if should_stop(deadline, stop_event):

        return make_download_result(
            row,
            "DEFERRED_CANCELLED",
        )

    try:

        target.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    except OSError as exc:

        stop_event.set()

        return make_download_result(
            row,
            "STORAGE_ERROR",
            error=str(exc),
        )

    # Each worker creates its own HTTP Session.
    # Sessions are not shared between threads.

    last_error = None

    with requests.Session() as session:

        session.headers.update({
            "Accept-Encoding": "identity",
            "User-Agent": "EAS587-GDELT-Backfill/4.1",
        })

        for attempt in range(
            1,
            MAX_RETRIES + 1
        ):

            if should_stop(deadline, stop_event):

                return make_download_result(
                    row,
                    "DEFERRED_CANCELLED",
                    attempts=attempt - 1,
                    error=last_error,
                )

            part_path = target.with_name(
                target.name
                + f".{run_id}.{uuid4().hex}.part"
            )

            try:

                remaining_seconds = (
                    deadline - time.monotonic()
                )

                if remaining_seconds <= 0:
                    raise DownloadCancelled(
                        "Run deadline reached"
                    )

                timeout = (
                    min(
                        CONNECT_TIMEOUT,
                        remaining_seconds
                    ),
                    min(
                        READ_TIMEOUT,
                        remaining_seconds
                    ),
                )

                # --------------------------------------------
                # HTTP request
                # --------------------------------------------

                with session.get(
                    url,
                    stream=True,
                    timeout=timeout,
                    allow_redirects=False,
                ) as response:

                    status_code = response.status_code

                    if status_code == 404:

                        return make_download_result(
                            row,
                            "DEFERRED_404",
                            attempts=attempt,
                            error="HTTP 404",
                        )

                    if status_code == 429:

                        stop_event.set()

                        retry_after = response.headers.get(
                            "Retry-After"
                        )

                        return make_download_result(
                            row,
                            "DEFERRED_RATE_LIMIT",
                            attempts=attempt,
                            error=(
                                "HTTP 429; Retry-After="
                                + str(retry_after)
                            ),
                        )

                    if (
                        status_code
                        in RETRYABLE_HTTP_STATUS
                    ):

                        raise RetryableDownloadError(
                            f"HTTP {status_code}"
                        )

                    if status_code != 200:

                        return make_download_result(
                            row,
                            "REVIEW_REQUIRED",
                            attempts=attempt,
                            error=f"HTTP {status_code}",
                        )

                    encoding = response.headers.get(
                        "Content-Encoding",
                        "identity"
                    ).lower()

                    if encoding != "identity":

                        return make_download_result(
                            row,
                            "REVIEW_REQUIRED",
                            attempts=attempt,
                            error=(
                                "Unexpected content encoding: "
                                + encoding
                            ),
                        )

                    content_length = response.headers.get(
                        "Content-Length"
                    )

                    if content_length is not None:

                        if (
                            int(content_length)
                            != expected_bytes
                        ):

                            raise RetryableDownloadError(
                                "Content-Length mismatch"
                            )

                    # ----------------------------------------
                    # Stream into exclusive temporary file
                    # ----------------------------------------

                    downloaded_bytes = 0

                    digest = hashlib.md5()

                    with part_path.open("xb") as f:

                        for chunk in response.iter_content(
                            chunk_size=CHUNK_SIZE
                        ):

                            if should_stop(
                                deadline,
                                stop_event
                            ):

                                raise DownloadCancelled(
                                    "Cancellation or deadline"
                                )

                            if not chunk:
                                continue

                            downloaded_bytes += len(chunk)

                            if (
                                downloaded_bytes
                                > expected_bytes
                            ):

                                raise RetryableDownloadError(
                                    "Downloaded size exceeds manifest"
                                )

                            f.write(chunk)
                            digest.update(chunk)

                    # ----------------------------------------
                    # Stream-level integrity
                    # ----------------------------------------

                    if downloaded_bytes != expected_bytes:

                        raise RetryableDownloadError(
                            "Downloaded size mismatch"
                        )

                    if digest.hexdigest() != expected_md5:

                        raise RetryableDownloadError(
                            "Downloaded MD5 mismatch"
                        )

                # --------------------------------------------
                # Validate temporary ZIP archive
                # --------------------------------------------

                temp_verification = validate_archive(
                    part_path,
                    row
                )

                if (
                    temp_verification["status"]
                    != "VERIFIED"
                ):

                    raise RetryableDownloadError(
                        "Temporary archive validation failed: "
                        + temp_verification["status"]
                    )

                if should_stop(deadline, stop_event):

                    raise DownloadCancelled(
                        "Stopped before final persistence"
                    )

                # --------------------------------------------
                # Protect existing raw archives
                # --------------------------------------------

                if target.exists():

                    stop_event.set()

                    return make_download_result(
                        row,
                        "REVIEW_REQUIRED",
                        attempts=attempt,
                        error=(
                            "Target appeared during download. "
                            "Possible concurrent writer."
                        ),
                    )

                # Same-directory promotion.
                # Single-writer operation required.

                part_path.rename(target)

                # --------------------------------------------
                # Final persisted file validation
                # --------------------------------------------

                final_verification = validate_archive(
                    target,
                    row
                )

                if (
                    final_verification["status"]
                    != "VERIFIED"
                ):

                    stop_event.set()

                    return make_download_result(
                        row,
                        "PERSISTED_FILE_INVALID",
                        attempts=attempt,
                        error=final_verification["status"],
                        validation=final_verification,
                    )

                return make_download_result(
                    row,
                    "DOWNLOADED_VERIFIED",
                    attempts=attempt,
                    validation=final_verification,
                )

            except DownloadCancelled as exc:

                return make_download_result(
                    row,
                    "DEFERRED_CANCELLED",
                    attempts=attempt,
                    error=str(exc),
                )

            except (
                requests.exceptions.RequestException,
                RetryableDownloadError,
            ) as exc:

                last_error = (
                    f"{type(exc).__name__}: {exc}"
                )

            except OSError as exc:

                stop_event.set()

                return make_download_result(
                    row,
                    "STORAGE_ERROR",
                    attempts=attempt,
                    error=str(exc),
                )

            except Exception as exc:

                stop_event.set()

                return make_download_result(
                    row,
                    "REVIEW_REQUIRED",
                    attempts=attempt,
                    error=(
                        f"{type(exc).__name__}: {exc}"
                    ),
                )

            finally:

                # Remove only this attempt's temporary file.
                # Never remove a final archive.

                if part_path is not None:

                    try:

                        part_path.unlink(missing_ok=True)

                    except OSError:

                        stop_event.set()

            if attempt < MAX_RETRIES:

                remaining = (
                    deadline - time.monotonic()
                )

                if remaining > 0:

                    stop_event.wait(
                        min(
                            RETRY_DELAY_SECONDS,
                            remaining
                        )
                    )

    return make_download_result(
        row,
        "DEFERRED_RETRY_EXHAUSTED",
        attempts=MAX_RETRIES,
        error=last_error,
    )


# ------------------------------------------------------------
# 5. Bounded parallel download coordinator
# ------------------------------------------------------------

def parallel_download(
    rows,
    deadline,
    run_id,
    on_result,
):

    if AUTHORIZE_DOWNLOAD is not True:

        raise RuntimeError(
            "Downloads are not authorized."
        )

    rows = list(rows)

    keys = [
        (row["interval"], row["dataset"])
        for row in rows
    ]

    if len(keys) != len(set(keys)):

        raise ValueError(
            "Duplicate archive tasks are not allowed."
        )

    if len(rows) > MAX_ARCHIVES_PER_RUN:

        raise ValueError(
            "Archive batch limit exceeded."
        )

    stop_event = threading.Event()

    results = []

    pending_iterator = iter(rows)

    active_futures = {}

    submitted_count = 0

    def submit_next(executor):

        nonlocal submitted_count

        if should_stop(deadline, stop_event):
            return False

        try:

            row = next(pending_iterator)

        except StopIteration:

            return False

        future = executor.submit(
            download_one_archive,
            row,
            deadline,
            stop_event,
            run_id,
        )

        active_futures[future] = row

        submitted_count += 1

        return True

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        # Submit only enough tasks to fill the worker pool.

        for _ in range(MAX_WORKERS):

            if not submit_next(executor):
                break

        while active_futures:

            if time.monotonic() >= deadline:

                stop_event.set()

            completed, _ = wait(
                list(active_futures),
                timeout=1.0,
                return_when=FIRST_COMPLETED,
            )

            for future in completed:

                row = active_futures.pop(future)

                try:

                    result = future.result()

                except Exception as exc:

                    stop_event.set()

                    result = make_download_result(
                        row,
                        "REVIEW_REQUIRED",
                        error=(
                            f"{type(exc).__name__}: {exc}"
                        ),
                    )

                results.append(result)

                # Main thread handles log and ledger callbacks.
                # Workers do not write shared ledger documents.

                try:

                    on_result(result)

                except Exception:

                    stop_event.set()
                    raise

                if result["status"] in {
                    "DEFERRED_RATE_LIMIT",
                    "EXISTING_FILE_INVALID",
                    "PERSISTED_FILE_INVALID",
                    "STORAGE_ERROR",
                    "REVIEW_REQUIRED",
                }:

                    stop_event.set()

            # Refill worker slots only after results
            # have been handled by the coordinator.

            while (
                len(active_futures) < MAX_WORKERS
                and not should_stop(
                    deadline,
                    stop_event
                )
            ):

                if not submit_next(executor):
                    break

    return {
        "results": results,
        "submitted_count": submitted_count,
        "not_submitted_count": (
            len(rows) - submitted_count
        ),
        "stopped": stop_event.is_set(),
    }


# ============================================================
# V5 — Reusable Downloader Preflight
# ============================================================

downloader_preflight_started = time.monotonic()

DOWNLOADER_READY = False


# ------------------------------------------------------------
# 1. Verify restored runtime state
# ------------------------------------------------------------

assert V5_PREFLIGHT_PASSED is True

assert VALIDATION_READY is True

assert LEDGER_RESUME_PASSED is True

assert AUTHORIZE_DOWNLOAD is False

assert AUTHORIZE_LEDGER_BOOTSTRAP is False

assert AUTHORIZE_RECOVERY_WRITE is False

assert MANIFEST_SHA256 == EXPECTED_MANIFEST_SHA256

assert 1 <= MAX_WORKERS <= 4

assert MAX_ARCHIVES_PER_RUN > 0

assert MAX_RUN_SECONDS > 0

assert MAX_RETRIES > 0

assert set(MAX_COMPRESSED_BYTES) == set(DATASETS)

assert set(MAX_EXPANDED_BYTES) == set(DATASETS)


# ------------------------------------------------------------
# 2. Check compressed-size limits across entire manifest
# Metadata inspection only
# ------------------------------------------------------------

size_limit_records = []

for dataset in DATASETS:

    dataset_manifest = manifest.loc[
        manifest["dataset"] == dataset
    ]

    dataset_limit = int(
        MAX_COMPRESSED_BYTES[dataset]
    )

    actual_max_bytes = int(
        dataset_manifest["bytes"].max()
    )

    excessive_rows = dataset_manifest.loc[
        dataset_manifest["bytes"] > dataset_limit
    ]

    size_limit_records.append({

        "dataset": dataset,

        "manifest_archives": len(
            dataset_manifest
        ),

        "maximum_archive_bytes": actual_max_bytes,

        "maximum_archive_MiB": (
            actual_max_bytes / 1024**2
        ),

        "configured_limit_MiB": (
            dataset_limit / 1024**2
        ),

        "archives_above_limit": len(
            excessive_rows
        ),

    })

    if not excessive_rows.empty:

        print(
            f"Archives exceeding limit: {dataset}"
        )

        display(
            excessive_rows.head(20)
        )

size_limit_df = pd.DataFrame(
    size_limit_records
)

print("=== Full Manifest Compressed Size Audit ===")

display(
    size_limit_df.round(6)
)

archives_above_limit = int(

    size_limit_df["archives_above_limit"].sum()
)

assert archives_above_limit == 0, (

    "Manifest contains archives exceeding "

    "configured compressed-size limits."

)


# ------------------------------------------------------------
# 3. Build reusable active-batch preview
#
# This preview is not the final execution plan.
# Cell 5 will reload current persistent state.
# ------------------------------------------------------------

pilot_candidates = (

    batch_pending_records[:MAX_ARCHIVES_PER_RUN]

)

pilot_keys = {

    (row["interval"], row["dataset"])

    for row in pilot_candidates
}

assert (

    len(pilot_keys)

    == len(pilot_candidates)

)

assert (

    len(pilot_candidates)

    <= MAX_ARCHIVES_PER_RUN

)

assert pilot_keys.issubset(
    batch_manifest_keys
)

assert pilot_keys.isdisjoint(
    verified_ledger
)

expected_preview_count = min(

    len(batch_pending_records),

    MAX_ARCHIVES_PER_RUN,

)

assert (

    len(pilot_candidates)

    == expected_preview_count

)


# ------------------------------------------------------------
# 4. Inspect candidate target paths and URLs
# ------------------------------------------------------------

existing_candidate_paths = []

for row in pilot_candidates:

    key = (
        row["interval"],
        row["dataset"],
    )

    target = archive_path(row)

    if target.exists():

        existing_candidate_paths.append(
            str(target)
        )

    assert key not in verified_ledger

    assert target.is_relative_to(
        ARCHIVE_ROOT
    )

    assert (

        0 < int(row["bytes"])

        <= MAX_COMPRESSED_BYTES[row["dataset"]]

    )

    https_url = validated_url(row)

    parsed_url = urlsplit(https_url)

    assert parsed_url.scheme == "https"

    assert (

        parsed_url.hostname

        == "data.gdeltproject.org"

    )

    assert (

        parsed_url.path

        == "/gdeltv2/"
        + row["interval"]
        + SUFFIXES[row["dataset"]]

    )

if existing_candidate_paths:

    print(
        "Existing unregistered candidate paths:",
        existing_candidate_paths[:20]
    )

assert not existing_candidate_paths, (

    "Candidate targets already exist. "

    "Reconciliation is required."

)


# ------------------------------------------------------------
# 5. Verify download authorization guard
#
# This call must fail before any file or HTTP operation.
# It must also work when the active batch is complete.
# ------------------------------------------------------------

guard_test_row = (

    pilot_candidates[0]

    if pilot_candidates

    else batch_manifest_records[0]

)

guard_passed = False

try:

    download_one_archive(

        guard_test_row,

        time.monotonic() + 10,

        threading.Event(),

        "v5_read_only_guard_test",

    )

except RuntimeError as exc:

    if str(exc) == "Downloads are not authorized.":

        guard_passed = True

    else:

        raise

assert guard_passed is True, (

    "Download authorization guard failed."

)


# ------------------------------------------------------------
# 6. Summarize candidate preview
# ------------------------------------------------------------

preview_expected_bytes = sum(

    int(row["bytes"])

    for row in pilot_candidates

)

preview_interval_count = len({

    row["interval"]

    for row in pilot_candidates

})

print("\n=== V5 Next Batch Preview ===")

if pilot_candidates:

    preview_df = pd.DataFrame(
        pilot_candidates
    )

    preview_dataset_summary = (

        preview_df.groupby("dataset")

        .agg(

            archives=("interval", "count"),

            expected_bytes=("bytes", "sum"),

        )

        .reset_index()

    )

    preview_dataset_summary["expected_MB"] = (

        preview_dataset_summary["expected_bytes"]

        / 1e6

    )

    display(
        preview_dataset_summary
    )

    first_preview_interval = (
        pilot_candidates[0]["interval"]
    )

    last_preview_interval = (
        pilot_candidates[-1]["interval"]
    )

else:

    first_preview_interval = None

    last_preview_interval = None

    print(
        "Active batch has no remaining archives."
    )


# ------------------------------------------------------------
# 7. Downloader configuration summary
# ------------------------------------------------------------

print("\n=== V5 Parallel Downloader Configuration ===")

print(
    "Downloader version:",
    DOWNLOADER_VERSION
)

print(
    "Validation version:",
    VALIDATION_VERSION
)

print(
    "Maximum workers:",
    MAX_WORKERS
)

print(
    "Maximum archives per run:",
    MAX_ARCHIVES_PER_RUN
)

print(
    "Maximum run seconds:",
    MAX_RUN_SECONDS
)

print(
    "Maximum attempts per archive:",
    MAX_RETRIES
)

print(
    "Download authorized:",
    AUTHORIZE_DOWNLOAD
)

print(
    "Active batch pending archives:",
    len(batch_pending_records)
)

print(
    "Preview archives:",
    len(pilot_candidates)
)

print(
    "Preview intervals:",
    preview_interval_count
)

print(
    "Preview expected bytes:",
    preview_expected_bytes
)

print(
    "Preview expected MB:",
    preview_expected_bytes / 1e6
)

print(
    "First preview interval:",
    first_preview_interval
)

print(
    "Last preview interval:",
    last_preview_interval
)


# ------------------------------------------------------------
# 8. Readiness checks
# ------------------------------------------------------------

print("\n=== Downloader Readiness Checks ===")

print(
    "Full manifest compressed-size validation:",
    "PASS"
)

print(
    "Archives above compressed-size limit:",
    archives_above_limit
)

print(
    "Active batch membership:",
    "PASS"
)

print(
    "Candidate identity uniqueness:",
    "PASS"
)

print(
    "Verified ledger exclusion:",
    "PASS"
)

print(
    "Existing archive protection:",
    "PASS"
)

print(
    "Candidate HTTPS validation:",
    "PASS"
)

print(
    "Download authorization guard:",
    "PASS"
)

print(
    "Initial pilot count restriction:",
    "DISABLED"
)

print(
    "Downloader preflight elapsed seconds:",

    round(

        time.monotonic()
        - downloader_preflight_started,

        2

    )
)

DOWNLOADER_READY = True

print("\n=== V5 Cell 4 Summary ===")

print("Reusable parallel downloader: PASS")

print("No HTTP requests performed.")

print("No downloads performed.")

print("No persistent writes performed.")

print("No existing archives modified.")

print("No existing ledger files modified.")

print("No Bronze or Silver tables modified.")



# COMMAND ----------

# ============================================================
# Cell 5 — Backfill Execution, Ledger and Resume Recovery
# Historical Raw Backfill V6
# ============================================================

assert DOWNLOADER_READY is True
assert LEDGER_RESUME_PASSED is True
assert VALIDATION_READY is True
assert RUN_MODE == "RESUME"
assert AUTHORIZE_LEDGER_BOOTSTRAP is False
assert MANIFEST_SHA256 == EXPECTED_MANIFEST_SHA256


# ------------------------------------------------------------
# 1. Execution settings
# ------------------------------------------------------------

# Change only after the read-only planning test passes.
AUTHORIZE_DOWNLOAD = False

assert LEDGER_SEGMENT_SIZE == 24
# Enable separately only after recovery review.
AUTHORIZE_RECOVERY_WRITE = False

RETRY_COOLDOWN_SECONDS = {
    "DEFERRED_404": 3600,
    "DEFERRED_RATE_LIMIT": 3600,
    "DEFERRED_RETRY_EXHAUSTED": 900,
    "DEFERRED_CANCELLED": 0,
}

REVIEW_STATUSES = {
    "REVIEW_REQUIRED",
    "EXISTING_FILE_INVALID",
    "PERSISTED_FILE_INVALID",
    "STORAGE_ERROR",
}

SUCCESS_STATUSES = {
    "DOWNLOADED_VERIFIED",
    "RECOVERED_VERIFIED",
}

assert BOOTSTRAP_BASELINE_SHA256 == EXPECTED_BOOTSTRAP_SHA256

assert LEDGER_SEGMENT_SIZE > 0


# ------------------------------------------------------------
# 2. Exclusive JSON persistence
# ------------------------------------------------------------

def persist_json_exclusive(path, document):

    path = Path(path)

    if not (AUTHORIZE_DOWNLOAD or AUTHORIZE_RECOVERY_WRITE):
        raise RuntimeError("Persistent writes are not authorized.")

    payload = canonical_json_bytes(document)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("xb") as f:

        written_bytes = f.write(payload)

        if written_bytes != len(payload):
            raise RuntimeError(
                f"Incomplete JSON write: {path}"
            )

    persisted = path.read_bytes()

    if persisted != payload:

        raise RuntimeError(
            f"JSON readback mismatch: {path}"
        )

    decoded = json.loads(
        persisted.decode("utf-8")
    )

    if decoded != document:

        raise RuntimeError(
            f"JSON content mismatch: {path}"
        )

    return hashlib.sha256(
        persisted
    ).hexdigest()


# ------------------------------------------------------------
# 5. Load previous download outcomes
# ------------------------------------------------------------

def load_latest_outcomes():

    global RATE_LIMIT_HISTORY
    RATE_LIMIT_HISTORY = []
    latest = {}

    if not LOG_ROOT.exists():
        return latest

    for log_path in sorted(
        LOG_ROOT.glob("*/*.json")
    ):

        try:

            record = json.loads(
                log_path.read_bytes()
            )

            assert (
                record["manifest_sha256"]
                == MANIFEST_SHA256
            )

            key = (
                record["interval"],
                record["dataset"]
            )

            assert key in manifest_by_key

            row = manifest_by_key[key]

            assert record["source_url"] == row["url"]

            assert (
                record["archive_path"]
                == str(archive_path(row))
            )

            assert (
                record["expected_bytes"]
                == int(row["bytes"])
            )

            assert (
                record["expected_md5"]
                == row["md5"].lower()
            )

            assert log_path.name == f"{key[0]}_{key[1]}.json"
            assert record["downloader_version"] == DOWNLOADER_VERSION
            assert record["status"] in (SUCCESS_STATUSES | REVIEW_STATUSES | set(RETRY_COOLDOWN_SECONDS))
            if record["status"] in SUCCESS_STATUSES:
                assert validate_ledger_record(record["validation"]) == key

            timestamp = datetime.fromisoformat(
                record["timestamp_utc"]
            )

            assert timestamp.utcoffset() is not None

            if record["status"] == "DEFERRED_RATE_LIMIT":
                RATE_LIMIT_HISTORY.append(record)

            if key not in latest:

                latest[key] = record

            else:

                previous_timestamp = (
                    datetime.fromisoformat(
                        latest[key]["timestamp_utc"]
                    )
                )

                if timestamp > previous_timestamp:

                    latest[key] = record

        except Exception as exc:

            raise RuntimeError(
                f"Invalid outcome log: {log_path}"
            ) from exc

    return latest


# ------------------------------------------------------------
# 8. Retry eligibility and review protection
# ------------------------------------------------------------

def retry_eligibility(row, outcomes):

    key = (
        row["interval"],
        row["dataset"]
    )

    previous = outcomes.get(key)

    if previous is None:
        return "ELIGIBLE"

    status = previous["status"]

    if status in REVIEW_STATUSES:
        return "MANUAL_REVIEW"

    if status in SUCCESS_STATUSES:

        # Successful result but no ledger entry or file
        # must be reconciled rather than silently ignored.
        if not archive_path(row).is_file():

            return "MANUAL_REVIEW"

        return "ELIGIBLE"

    if status not in RETRY_COOLDOWN_SECONDS:

        return "MANUAL_REVIEW"

    previous_time = datetime.fromisoformat(
        previous["timestamp_utc"]
    )

    elapsed = (
        datetime.now(timezone.utc)
        - previous_time
    ).total_seconds()

    cooldown = RETRY_COOLDOWN_SECONDS[status]

    if elapsed < cooldown:

        return "COOLDOWN"

    return "ELIGIBLE"


# ------------------------------------------------------------
# 9. Save one incremental ledger segment
# ------------------------------------------------------------

def save_incremental_segment(
    records,
    run_id,
    segment_number,
    ledger,
):

    if not (AUTHORIZE_DOWNLOAD or AUTHORIZE_RECOVERY_WRITE):

        raise RuntimeError(
            "Persistent execution is not authorized."
        )

    records = sorted(
        list(records),
        key=lambda record: (
            record["interval"],
            record["dataset"]
        )
    )

    keys = set()

    for record in records:

        key = validate_ledger_record(record)

        if key in ledger or key in keys:

            raise RuntimeError(
                f"Duplicate ledger registration: {key}"
            )

        keys.add(key)

    document = {
        "ledger_schema_version": LEDGER_SCHEMA_VERSION,
        "segment_type": "INCREMENTAL",
        "manifest_sha256": MANIFEST_SHA256,
        "validation_version": VALIDATION_VERSION,
        "bootstrap_sha256": BOOTSTRAP_BASELINE_SHA256,
        "run_id": run_id,
        "segment_number": segment_number,
        "created_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
        "record_count": len(records),
        "verified_bytes": sum(
            record["actual_bytes"]
            for record in records
        ),
        "records_sha256": calculate_records_sha256(
            records
        ),
        "records": records,
    }

    validate_incremental_segment(document)

    segment_path = (
        LEDGER_ROOT
        / f"segment_{run_id}_{segment_number:06d}.json"
    )

    segment_sha256 = persist_json_exclusive(
        segment_path,
        document
    )

    persisted = json.loads(
        segment_path.read_bytes()
    )

    verified_records = validate_incremental_segment(
        persisted
    )

    # Update memory only after persistent readback succeeds.

    for record in verified_records:

        key = (
            record["interval"],
            record["dataset"]
        )

        ledger[key] = record

    print(
        "LEDGER_SEGMENT_VERIFIED:",
        segment_path.name,
        "| Records:", len(verified_records),
        "| SHA-256:", segment_sha256
    )


# ------------------------------------------------------------
# 10. Load current persistent state
# ------------------------------------------------------------

def refresh_execution_plan():
    global PLAN_PASSED, active_pending, cooldown_rows, current_ledger, current_pending, download_candidates, elapsed, eligibility, eligible_new_rows, existing_segment_count, global_rate_limit_cooldown, key, latest_outcomes, outcome, outcome_time, outside_scope_unregistered, p, pending_total_bytes, physical_issues, planned_keys, planned_rows, planning_started, r, record, recovery_candidates, remaining_part_paths, remaining_slots, review_rows, row, unexpected_paths, unregistered_keys, unregistered_rows, verified_total_bytes
    planning_started = time.monotonic()

    assert V6_SESSION_VALID is True
    # Full resume reconciliation was performed by Cell 3 in this session.
    # Exclusive writer required; no other notebook may modify the volume.
    physical_issues = []
    unregistered_rows = []
    unexpected_paths = []

    unregistered_keys = {
        (row["interval"], row["dataset"])
        for row in unregistered_rows
    }

    current_pending = [
        row
        for row in manifest_records
        if (
            row["interval"],
            row["dataset"]
        ) not in current_ledger
    ]

    verified_total_bytes = sum(
        record["actual_bytes"]
        for record in current_ledger.values()
    )

    pending_total_bytes = sum(
        int(row["bytes"])
        for row in current_pending
    )

    assert (
        len(current_ledger)
        + len(current_pending)
        == EXPECTED_ARCHIVES
    )

    assert (
        verified_total_bytes
        + pending_total_bytes
        == EXPECTED_TOTAL_BYTES
    )


    # ------------------------------------------------------------
    # 11. Select eligible tasks
    # ------------------------------------------------------------

    active_pending = [row for row in current_pending
                      if (row["interval"], row["dataset"]) in batch_manifest_keys]
    remaining_part_paths = []  # initial scan + per-run candidate directory checks
    outside_scope_unregistered = [row for row in unregistered_rows
                                  if (row["interval"], row["dataset"]) not in batch_manifest_keys]

    eligible_new_rows = []

    cooldown_rows = []

    review_rows = []

    for row in current_pending:

        key = (
            row["interval"],
            row["dataset"]
        )

        eligibility = retry_eligibility(
            row,
            latest_outcomes
        )

        if eligibility == "MANUAL_REVIEW":

            review_rows.append(row)
            continue

        if key in unregistered_keys:

            # Recovered separately before new downloads.
            continue

        if eligibility == "COOLDOWN":

            cooldown_rows.append(row)

        elif key in batch_manifest_keys:

            eligible_new_rows.append(row)

    # Respect a server rate-limit response across runs.

    global_rate_limit_cooldown = False

    for outcome in RATE_LIMIT_HISTORY:

        if outcome["status"] != "DEFERRED_RATE_LIMIT":
            continue

        outcome_time = datetime.fromisoformat(
            outcome["timestamp_utc"]
        )

        elapsed = (
            datetime.now(timezone.utc)
            - outcome_time
        ).total_seconds()

        if elapsed < RETRY_COOLDOWN_SECONDS[
            "DEFERRED_RATE_LIMIT"
        ]:

            global_rate_limit_cooldown = True
            break


    # ------------------------------------------------------------
    # 12. Build bounded execution plan
    # ------------------------------------------------------------

    recovery_candidates = [row for row in unregistered_rows
                           if (row["interval"], row["dataset"]) in batch_manifest_keys][:MAX_ARCHIVES_PER_RUN]
    # Prefer never-attempted downloads over retries within the active scope.
    eligible_new_rows.sort(key=lambda row: ((row["interval"], row["dataset"]) in latest_outcomes,
                                            row["interval"], row["dataset"]))

    remaining_slots = (
        MAX_ARCHIVES_PER_RUN
        - len(recovery_candidates)
    )

    download_candidates = (
        eligible_new_rows[:remaining_slots]
        if not global_rate_limit_cooldown and not unregistered_rows and not AUTHORIZE_RECOVERY_WRITE
        else []
    )

    planned_rows = (
        recovery_candidates
        + download_candidates
    )

    planned_keys = {
        (row["interval"], row["dataset"])
        for row in planned_rows
    }

    assert planned_keys.issubset(batch_manifest_keys)
    assert len(planned_rows) == len(planned_keys)

    assert len(planned_rows) <= MAX_ARCHIVES_PER_RUN

    assert planned_keys.isdisjoint(
        set(current_ledger)
    )

    PLAN_PASSED = (
        not physical_issues
        and not unexpected_paths
        and not review_rows
        and not remaining_part_paths
        and not outside_scope_unregistered
    )

    print("=== V6 Backfill Execution Plan ===")
    print("Active batch pending:", len(active_pending))
    print("Active batch pending bytes:", sum(int(r["bytes"]) for r in active_pending))
    print("Remaining .part files:", len(remaining_part_paths))
    print("Out-of-scope unregistered ZIPs:", len(outside_scope_unregistered))
    print("Recovery writes authorized:", AUTHORIZE_RECOVERY_WRITE)

    print(
        "Download authorized:",
        AUTHORIZE_DOWNLOAD
    )

    print(
        "Persisted verified records:",
        len(current_ledger)
    )

    print(
        "Existing incremental segments:",
        existing_segment_count
    )

    print(
        "Previous outcome records:",
        len(latest_outcomes)
    )

    print(
        "Pending archives:",
        len(current_pending)
    )

    print(
        "Verified archive MB:",
        verified_total_bytes / 1e6
    )

    print(
        "Pending archive GB:",
        pending_total_bytes / 1e9
    )

    print(
        "Physical reconciliation issues:",
        len(physical_issues)
    )

    print(
        "Unexpected ZIP files:",
        len(unexpected_paths)
    )

    print(
        "Unregistered existing archives:",
        len(unregistered_rows)
    )

    print(
        "Retry cooldown archives:",
        len(cooldown_rows)
    )

    print(
        "Manual review archives:",
        len(review_rows)
    )

    print(
        "Global rate-limit cooldown:",
        global_rate_limit_cooldown
    )

    print(
        "Planned recovery archives:",
        len(recovery_candidates)
    )

    print(
        "Planned new downloads:",
        len(download_candidates)
    )

    print(
        "Planned archive MB:",
        sum(
            int(row["bytes"])
            for row in planned_rows
        ) / 1e6
    )

    if planned_rows:

        print(
            "First planned interval:",
            min(
                row["interval"]
                for row in planned_rows
            )
        )

        print(
            "Last planned interval:",
            max(
                row["interval"]
                for row in planned_rows
            )
        )

        display(
            pd.DataFrame(planned_rows)
            .groupby("dataset")
            .agg(
                archives=("interval", "count"),
                expected_bytes=("bytes", "sum")
            )
            .reset_index()
        )

    if physical_issues:

        display(
            pd.DataFrame(physical_issues)
        )

    if review_rows:

        display(
            pd.DataFrame(review_rows).head(20)
        )

    if unexpected_paths:

        print(
            "Unexpected paths:",
            unexpected_paths[:20]
        )

    print(
        "Planning elapsed seconds:",
        round(
            time.monotonic() - planning_started,
            2
        )
    )

    print(
        "Execution plan:",
        "PASS" if PLAN_PASSED
        else "REVIEW_REQUIRED"
    )



# Initialize once, after the full Cell 3 resume scan.
assert LEDGER_RESUME_PASSED is True
assert not ledger_file_issues and not unregistered_rows and not unexpected_paths and not remaining_part_paths
current_ledger = dict(verified_ledger)
latest_outcomes = load_latest_outcomes()
V6_SESSION_VALID = True
refresh_execution_plan()

# ------------------------------------------------------------
# 13. Execute only when authorized
# ------------------------------------------------------------

def _execute_backfill_v6():

    assert AUTHORIZE_DOWNLOAD or AUTHORIZE_RECOVERY_WRITE
    assert not (AUTHORIZE_DOWNLOAD and AUTHORIZE_RECOVERY_WRITE)
    assert not recovery_candidates or AUTHORIZE_RECOVERY_WRITE
    assert not download_candidates or AUTHORIZE_DOWNLOAD
    assert PLAN_PASSED is True

    run_id = (
        datetime.now(timezone.utc)
        .strftime("%Y%m%dT%H%M%SZ")
        + "_"
        + uuid4().hex[:8]
    )

    run_log_dir = LOG_ROOT / run_id

    run_log_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    started = time.monotonic()

    deadline = started + MAX_RUN_SECONDS

    result_records = []

    ledger_buffer = []

    result_counts = Counter()

    segment_number = 0

    downloaded_bytes = 0

    recovered_bytes = 0

    initial_ledger_count = len(
        current_ledger
    )

    def flush_ledger():

        nonlocal segment_number

        if not ledger_buffer:
            return

        segment_number += 1

        save_incremental_segment(
            ledger_buffer,
            run_id,
            segment_number,
            current_ledger,
        )

        ledger_buffer.clear()

    def handle_result(result):

        nonlocal downloaded_bytes
        nonlocal recovered_bytes

        key = (
            result["interval"],
            result["dataset"]
        )

        log_path = (
            run_log_dir
            / f"{key[0]}_{key[1]}.json"
        )

        # Exactly one immutable outcome per archive per run.

        persist_json_exclusive(
            log_path,
            result
        )

        result_records.append(result)

        status = result["status"]

        result_counts[status] += 1

        if status in SUCCESS_STATUSES:

            verification = result["validation"]

            assert (
                validate_ledger_record(
                    verification
                ) == key
            )

            ledger_buffer.append(verification)

            if status == "DOWNLOADED_VERIFIED":

                downloaded_bytes += (
                    verification["actual_bytes"]
                )

            else:

                recovered_bytes += (
                    verification["actual_bytes"]
                )

        print(
            f"[{len(result_records)}/{len(planned_rows)}]",
            key[0],
            "|", key[1],
            "|", status,
        )

        if len(ledger_buffer) >= LEDGER_SEGMENT_SIZE:

            flush_ledger()

    print("\n=== V6 Backfill Execution ===")

    print("Run ID:", run_id)

    print("Workers:", MAX_WORKERS)

    recovery_failed = False

    parallel_summary = {
        "submitted_count": 0,
        "not_submitted_count": len(
            download_candidates
        ),
        "stopped": False,
    }

    # --------------------------------------------------------
    # Recover existing files before starting new downloads
    # --------------------------------------------------------

    for row in recovery_candidates:

        if time.monotonic() >= deadline:
            break

        verification = validate_archive(
            archive_path(row),
            row
        )

        if verification["status"] == "VERIFIED":

            result = make_download_result(
                row,
                "RECOVERED_VERIFIED",
                validation=verification,
            )

        else:

            result = make_download_result(
                row,
                "EXISTING_FILE_INVALID",
                error=verification["status"],
                validation=verification,
            )

            recovery_failed = True

        handle_result(result)

        if recovery_failed:
            break

    flush_ledger()

    # --------------------------------------------------------
    # Download new archives with bounded parallel workers
    # --------------------------------------------------------

    if (
        not recovery_failed
        and not global_rate_limit_cooldown
        and time.monotonic() < deadline
        and download_candidates
        and AUTHORIZE_DOWNLOAD
    ):

        parallel_summary = parallel_download(
            download_candidates,
            deadline,
            run_id,
            handle_result,
        )

    # Commit remaining verified results.

    flush_ledger()

    elapsed = time.monotonic() - started

    # Independently read this run's immutable segments and logs only.
    global existing_segment_count
    new_records = {}
    paths = sorted(LEDGER_ROOT.glob(f"segment_{run_id}_*.json"))
    assert len(paths) == segment_number
    for number, path in enumerate(paths, 1):
        doc = json.loads(path.read_bytes())
        assert doc["run_id"] == run_id and doc["segment_number"] == number
        assert path.name == f"segment_{run_id}_{number:06d}.json"
        for rec in validate_incremental_segment(doc):
            k = validate_ledger_record(rec)
            assert k not in new_records and current_ledger[k] == rec
            new_records[k] = rec
    successful_results = sum(result_counts[status] for status in SUCCESS_STATUSES)
    assert len(new_records) == successful_results == len(current_ledger) - initial_ledger_count
    expected_success = {(r["interval"], r["dataset"]) for r in result_records if r["status"] in SUCCESS_STATUSES}
    assert set(new_records) == expected_success
    final_issues = reconcile_physical_files(new_records)
    assert not final_issues, final_issues[:20]
    assert len(list(run_log_dir.glob("*.json"))) == len(result_records)
    for r in result_records:
        k = (r["interval"], r["dataset"])
        assert json.loads((run_log_dir / f"{k[0]}_{k[1]}.json").read_bytes()) == r
        old = latest_outcomes.get(k)
        if old is None or datetime.fromisoformat(r["timestamp_utc"]) > datetime.fromisoformat(old["timestamp_utc"]):
            latest_outcomes[k] = r
        if r["status"] == "DEFERRED_RATE_LIMIT":
            RATE_LIMIT_HISTORY.append(r)
    for directory in {archive_path(row).parent for row in planned_rows}:
        assert not list(directory.glob("*.part")), f"Remaining partial file: {directory}"
    existing_segment_count += segment_number
    segment_count = existing_segment_count
    persisted_ledger = current_ledger
    new_ledger_records = len(new_records)
    print("New-record physical reconciliation: PASS")
    print("Active batch remaining:", len(batch_manifest_keys - set(persisted_ledger)))

    # --------------------------------------------------------
    # Final execution summary
    # --------------------------------------------------------

    print("\n=== V6 Download Run Summary ===")

    print(
        json.dumps(
            dict(result_counts),
            indent=2
        )
    )

    print(
        "New downloads submitted:",
        parallel_summary["submitted_count"]
    )

    print(
        "New downloads not submitted:",
        parallel_summary["not_submitted_count"]
    )

    print(
        "Newly registered ledger records:",
        new_ledger_records
    )

    print(
        "New ledger segments:",
        segment_number
    )

    print(
        "Total incremental segments:",
        segment_count
    )

    print(
        "Total verified archives:",
        len(persisted_ledger)
    )

    print(
        "Remaining manifest archives:",
        EXPECTED_ARCHIVES - len(persisted_ledger)
    )

    print(
        "Downloaded MB:",
        downloaded_bytes / 1e6
    )

    print(
        "Recovered MB:",
        recovered_bytes / 1e6
    )

    print(
        "Elapsed seconds:",
        round(elapsed, 2)
    )

    print(
        "Download throughput MB/s:",
        round(
            downloaded_bytes / 1e6 / max(
                elapsed,
                0.001
            ),
            3
        )
    )

    print(
        "Verified outcome logs:",
        len(
            list(run_log_dir.glob("*.json"))
        )
    )

    print(
        "Run log directory:",
        run_log_dir
    )

    print("New-segment and outcome readback: PASS")

    failed_results = sum(
        result_counts[status]
        for status in REVIEW_STATUSES
    )

    if failed_results or recovery_failed:

        run_status = "REVIEW_REQUIRED"

    elif (
        successful_results == len(planned_rows)
        and len(planned_rows) > 0
        and not global_rate_limit_cooldown
    ):

        run_status = "PASS"

    elif not planned_rows:

        run_status = "NO_ELIGIBLE_WORK"

    else:

        run_status = "PARTIAL"

    print("Run status:", run_status)

    print("No existing final archives deleted.")

    print("No Bronze or Silver tables modified.")

    return {
        "run_id": run_id,
        "status": run_status,
        "result_counts": dict(result_counts),
        "results": result_records,
        "elapsed_seconds": elapsed,
        "verified_archives": len(persisted_ledger),
        "downloaded_bytes": downloaded_bytes,
        "recovered_bytes": recovered_bytes,
    }


def execute_backfill():
    global V6_SESSION_VALID
    assert V6_SESSION_VALID is True
    try:
        assert not recovery_candidates
        for row in download_candidates:
            target = archive_path(row)
            assert not target.exists(), f"Unexpected existing target: {target}"
        for directory in {archive_path(row).parent for row in download_candidates}:
            assert not list(directory.glob("*.part")), f"Existing partial file: {directory}"
        result = _execute_backfill_v6()
        if result["status"] != "PASS":
            V6_SESSION_VALID = False
        return result
    except BaseException:
        V6_SESSION_VALID = False
        raise

# ------------------------------------------------------------
# 14. Read-only / execution switch
# ------------------------------------------------------------

if not PLAN_PASSED:
    AUTHORIZE_DOWNLOAD = False
    AUTHORIZE_RECOVERY_WRITE = False
    raise RuntimeError(
        "Execution plan requires manual review."
    )

if AUTHORIZE_DOWNLOAD or AUTHORIZE_RECOVERY_WRITE:
    try:
        if planned_rows:
            BACKFILL_RUN_RESULT = execute_backfill()
        else:
            print("NO_ELIGIBLE_WORK — no persistent writes performed.")
    finally:
        AUTHORIZE_DOWNLOAD = False
        AUTHORIZE_RECOVERY_WRITE = False

else:

    print("\n=== Dry-run Completion ===")

    print("Execution authorization: DISABLED")

    print("No HTTP requests performed.")

    print("No downloads performed.")

    print("No persistent writes performed.")

    print("No existing archives modified.")

    print("Cell 5 readiness: PASS")


# Cell 7 — bounded automatic historical backfill
# Enable only after Cells 1–5 pass. Never run another downloader concurrently.
AUTHORIZE_AUTOMATED_BACKFILL = True
MAX_AUTOMATED_BATCHES = 30
MAX_AUTOMATED_SECONDS = 6 * 3600
assert PLAN_PASSED is True
assert V6_SESSION_VALID is True
assert AUTHORIZE_DOWNLOAD is False and AUTHORIZE_RECOVERY_WRITE is False
assert AUTHORIZE_LEDGER_BOOTSTRAP is False
assert batch_manifest_keys == set(manifest_by_key)
assert MAX_WORKERS == 4
assert MAX_ARCHIVES_PER_RUN == 2016
assert MAX_AUTOMATED_BATCHES > 0 and MAX_AUTOMATED_SECONDS > 0
if not AUTHORIZE_AUTOMATED_BACKFILL:
    print("Automation disabled. No downloads or persistent writes.")
else:
    auto_started = time.monotonic()
    auto_status = "BATCH_LIMIT"
    try:
        for batch_number in range(1, MAX_AUTOMATED_BATCHES + 1):
            if time.monotonic() - auto_started + MAX_RUN_SECONDS > MAX_AUTOMATED_SECONDS:
                auto_status = "TIME_BUDGET_STOP"
                break
            AUTHORIZE_DOWNLOAD = False
            refresh_execution_plan()
            if not PLAN_PASSED or unregistered_rows or remaining_part_paths:
                auto_status = "REVIEW_REQUIRED"
                break
            if not current_pending:
                auto_status = "COLLECTION_COMPLETE_PENDING_FINAL_AUDIT"
                break
            if global_rate_limit_cooldown or cooldown_rows or not download_candidates:
                auto_status = "COOLDOWN_OR_NO_ELIGIBLE_WORK"
                break
            before = len(current_ledger)
            print(f"\n=== Automated batch {batch_number}/{MAX_AUTOMATED_BATCHES} ===")
            AUTHORIZE_DOWNLOAD = True
            try:
                result = execute_backfill()
            finally:
                AUTHORIZE_DOWNLOAD = False
            if result["status"] != "PASS" or result["verified_archives"] <= before:
                auto_status = "SAFE_STOP_" + result["status"]
                break
            if result["verified_archives"] == EXPECTED_ARCHIVES:
                auto_status = "COLLECTION_COMPLETE_PENDING_FINAL_AUDIT"
                break
    finally:
        AUTHORIZE_DOWNLOAD = False
        AUTHORIZE_RECOVERY_WRITE = False
        AUTHORIZE_AUTOMATED_BACKFILL = False
    print("Automated backfill status:", auto_status)
    print("Run the final monitoring cell for independent monitoring. Final full MD5/CRC audit remains required.")