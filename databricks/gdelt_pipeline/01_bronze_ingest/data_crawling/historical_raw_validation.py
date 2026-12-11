# Databricks notebook source

# ============================================================
# Step 6A — Historical Raw Final Audit
# Cell 1 — Configuration & Manifest Verification
# ============================================================

from pathlib import Path
from itertools import product
import hashlib
import time
import pandas as pd

started = time.monotonic()

# ------------------------------------------------------------
# 1. Configuration
# ------------------------------------------------------------

ROOT = Path("/Volumes/workspace/gdelt/gdelt_direct_raw")

MANIFEST_PATH = (
    ROOT / "manifests" / "gdelt_20260615_20261114.csv"
)

ARCHIVE_ROOT = ROOT / "archives"
LEDGER_ROOT = ROOT / "ledger_v4"
LOG_ROOT = ROOT / "logs_v4"

BOOTSTRAP_PATH = LEDGER_ROOT / "bootstrap_20260615.json"

EXPECTED_MANIFEST_SHA256 = (
    "492dedeb92d41702aff8fa668737a64e17"
    "e0d0c681ec6e8753758352da99624e"
)

EXPECTED_BOOTSTRAP_SHA256 = (
    "1f89f85f3c3b891e508767d2db092ae202"
    "71de8c50df360d2caf3e16d325f726"
)

START_INTERVAL = "20260615000000"
END_INTERVAL_EXCLUSIVE = "20261115000000"

EXPECTED_DAYS = 153
EXPECTED_INTERVALS = 14688
EXPECTED_ARCHIVES = 44064
EXPECTED_TOTAL_BYTES = 65783952648

EXPECTED_BOOTSTRAP_RECORDS = 288
EXPECTED_INCREMENTAL_SEGMENTS = 1824
EXPECTED_SEGMENT_SIZE = 24

DATASETS = ("events", "mentions", "gkg")

SUFFIXES = {
    "events": ".export.CSV.zip",
    "mentions": ".mentions.CSV.zip",
    "gkg": ".gkg.csv.zip"
}

EXPECTED_COLUMNS = {
    "events": 61,
    "mentions": 16,
    "gkg": 27
}

EXPECTED_DATASET_BYTES = {
    "events": 951355479,
    "mentions": 1336775409,
    "gkg": 63495821760
}

# All persistent writes remain disabled.

AUTHORIZE_DOWNLOAD = False
AUTHORIZE_ARCHIVE_MODIFICATION = False
AUTHORIZE_LEDGER_MODIFICATION = False
AUTHORIZE_AUDIT_WRITE = False
AUTHORIZE_BRONZE_INGESTION = False

AUDIT_PREFLIGHT_PASSED = False

# ------------------------------------------------------------
# 2. Verify required paths
# ------------------------------------------------------------

assert ROOT.is_dir(), "Raw volume is missing."
assert MANIFEST_PATH.is_file(), "Manifest is missing."
assert ARCHIVE_ROOT.is_dir(), "Archive directory is missing."
assert LEDGER_ROOT.is_dir(), "Ledger directory is missing."
assert LOG_ROOT.is_dir(), "Log directory is missing."
assert BOOTSTRAP_PATH.is_file(), "Bootstrap ledger is missing."

print("=== Required Paths ===")
print("Raw volume:", ROOT)
print("Manifest:", MANIFEST_PATH)
print("Archives:", ARCHIVE_ROOT)
print("Ledger:", LEDGER_ROOT)
print("Logs:", LOG_ROOT)
print("Path verification: PASS")

# ------------------------------------------------------------
# 3. Verify immutable reference hashes
# ------------------------------------------------------------

def file_sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


manifest_sha256 = file_sha256(MANIFEST_PATH)
bootstrap_sha256 = file_sha256(BOOTSTRAP_PATH)

assert manifest_sha256 == EXPECTED_MANIFEST_SHA256, (
    "Manifest SHA-256 mismatch."
)

assert bootstrap_sha256 == EXPECTED_BOOTSTRAP_SHA256, (
    "Bootstrap SHA-256 mismatch."
)

print("\n=== Reference Hash Verification ===")
print("Manifest SHA-256:", manifest_sha256)
print("Bootstrap SHA-256:", bootstrap_sha256)
print("Reference hashes: PASS")

# ------------------------------------------------------------
# 4. Load and validate the official manifest
# ------------------------------------------------------------

manifest = pd.read_csv(
    MANIFEST_PATH,
    dtype={
        "interval": str,
        "dataset": str,
        "bytes": "int64",
        "md5": str,
        "url": str
    }
)

required_columns = {
    "interval", "dataset", "bytes", "md5", "url"
}

assert set(manifest.columns) == required_columns
assert not manifest.isna().any().any()
assert len(manifest) == EXPECTED_ARCHIVES

assert set(manifest["dataset"]) == set(DATASETS)
assert manifest["bytes"].gt(0).all()

assert manifest["md5"].str.fullmatch(
    r"[0-9a-fA-F]{32}"
).all()

assert manifest["interval"].str.fullmatch(
    r"\d{14}"
).all()

duplicate_keys = int(
    manifest.duplicated(
        subset=["interval", "dataset"]
    ).sum()
)

assert duplicate_keys == 0

manifest = manifest.sort_values(
    ["interval", "dataset"]
).reset_index(drop=True)

# ------------------------------------------------------------
# 5. Independently reconstruct expected coverage
# ------------------------------------------------------------

start = pd.to_datetime(
    START_INTERVAL,
    format="%Y%m%d%H%M%S",
    utc=True
)

end = pd.to_datetime(
    END_INTERVAL_EXCLUSIVE,
    format="%Y%m%d%H%M%S",
    utc=True
)

expected_intervals = pd.date_range(
    start=start,
    end=end,
    freq="15min",
    inclusive="left"
).strftime("%Y%m%d%H%M%S").tolist()

assert (end - start).days == EXPECTED_DAYS
assert len(expected_intervals) == EXPECTED_INTERVALS

expected_keys = set(
    product(expected_intervals, DATASETS)
)

actual_keys = set(
    zip(
        manifest["interval"],
        manifest["dataset"]
    )
)

missing_keys = expected_keys - actual_keys
unexpected_keys = actual_keys - expected_keys

assert len(missing_keys) == 0
assert len(unexpected_keys) == 0
assert len(actual_keys) == EXPECTED_ARCHIVES

# ------------------------------------------------------------
# 6. Verify dataset totals and URLs
# ------------------------------------------------------------

dataset_summary = (
    manifest.groupby("dataset")
    .agg(
        archives=("interval", "size"),
        intervals=("interval", "nunique"),
        total_bytes=("bytes", "sum"),
        min_bytes=("bytes", "min"),
        max_bytes=("bytes", "max")
    )
    .reset_index()
)

dataset_summary["total_gb"] = (
    dataset_summary["total_bytes"] / 1e9
)

for row in dataset_summary.itertuples(index=False):

    assert row.archives == EXPECTED_INTERVALS
    assert row.intervals == EXPECTED_INTERVALS

    assert (
        row.total_bytes
        == EXPECTED_DATASET_BYTES[row.dataset]
    )

total_bytes = int(manifest["bytes"].sum())

assert total_bytes == EXPECTED_TOTAL_BYTES

from urllib.parse import urlsplit

allowed_hosts = {
    "data.gdeltproject.org"
}

for row in manifest.itertuples(index=False):

    parsed = urlsplit(row.url)

    expected_filename = (
        row.interval + SUFFIXES[row.dataset]
    )

    assert parsed.scheme in ("http", "https")
    assert parsed.netloc in allowed_hosts
    assert not parsed.query
    assert not parsed.fragment

    assert parsed.path == (
        "/gdeltv2/" + expected_filename
    )

# ------------------------------------------------------------
# 7. Build reusable manifest indexes
# ------------------------------------------------------------

manifest_records = manifest.to_dict("records")

manifest_by_key = {
    (row["interval"], row["dataset"]): row
    for row in manifest_records
}

def archive_path(row):

    ts = row["interval"]

    return (
        ARCHIVE_ROOT
        / ts[:4]
        / ts[4:6]
        / ts[6:8]
        / ts
        / (ts + SUFFIXES[row["dataset"]])
    )

manifest_by_path = {
    str(archive_path(row)): row
    for row in manifest_records
}

assert len(manifest_by_key) == EXPECTED_ARCHIVES
assert len(manifest_by_path) == EXPECTED_ARCHIVES

# ------------------------------------------------------------
# 8. Final preflight report
# ------------------------------------------------------------

print("\n=== Manifest Dataset Summary ===")
display(dataset_summary)

print("\n=== Manifest Coverage Verification ===")
print("Start:", expected_intervals[0])
print("Last interval:", expected_intervals[-1])
print("End exclusive:", END_INTERVAL_EXCLUSIVE)
print("Expected days:", EXPECTED_DAYS)
print("Expected intervals:", EXPECTED_INTERVALS)
print("Expected archives:", EXPECTED_ARCHIVES)
print("Manifest archives:", len(manifest))
print("Manifest bytes:", total_bytes)
print("Manifest GB:", total_bytes / 1e9)
print("Duplicate keys:", duplicate_keys)
print("Missing keys:", len(missing_keys))
print("Unexpected keys:", len(unexpected_keys))

assert not any([
    AUTHORIZE_DOWNLOAD,
    AUTHORIZE_ARCHIVE_MODIFICATION,
    AUTHORIZE_LEDGER_MODIFICATION,
    AUTHORIZE_AUDIT_WRITE,
    AUTHORIZE_BRONZE_INGESTION
])

AUDIT_PREFLIGHT_PASSED = True

print("\n=== Authorization Status ===")
print("Download authorized:", AUTHORIZE_DOWNLOAD)
print(
    "Archive modification authorized:",
    AUTHORIZE_ARCHIVE_MODIFICATION
)
print(
    "Ledger modification authorized:",
    AUTHORIZE_LEDGER_MODIFICATION
)
print("Audit writes authorized:", AUTHORIZE_AUDIT_WRITE)
print(
    "Bronze ingestion authorized:",
    AUTHORIZE_BRONZE_INGESTION
)

print("\n=== Final Preflight Result ===")
print("No HTTP requests performed.")
print("No downloads performed.")
print("No persistent writes performed.")
print("No existing archives modified.")
print("No Bronze or Silver tables modified.")

print(
    "Elapsed seconds:",
    round(time.monotonic() - started, 2)
)

print("AUDIT_PREFLIGHT_PASSED:", AUDIT_PREFLIGHT_PASSED)
print("Cell 1 status: PASS")


# COMMAND ----------


# ============================================================
# Step 6A — Historical Raw Final Audit
# Cell 2 — Persistent Ledger Audit
# ============================================================

import json
import hashlib
import time

from collections import Counter
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

ledger_started = time.monotonic()

LEDGER_AUDIT_PASSED = False

# ------------------------------------------------------------
# 1. Authorization and prerequisite checks
# ------------------------------------------------------------

assert AUDIT_PREFLIGHT_PASSED is True

assert not any([
    AUTHORIZE_DOWNLOAD,
    AUTHORIZE_ARCHIVE_MODIFICATION,
    AUTHORIZE_LEDGER_MODIFICATION,
    AUTHORIZE_AUDIT_WRITE,
    AUTHORIZE_BRONZE_INGESTION
])

LEDGER_SCHEMA_VERSION = "1.0"
VALIDATION_VERSION = "gdelt_raw_zip_v4.1"

BOOTSTRAP_START_INTERVAL = "20260615000000"
BOOTSTRAP_END_INTERVAL_EXCLUSIVE = "20260616000000"
EXPECTED_BOOTSTRAP_BYTES = 482272459

MAX_EXPANDED_BYTES = {
    "events": 128 * 1024**2,
    "mentions": 128 * 1024**2,
    "gkg": 256 * 1024**2
}

LEDGER_AUDIT_WORKERS = 4

expected_bootstrap_keys = {
    key for key in manifest_by_key
    if (
        BOOTSTRAP_START_INTERVAL
        <= key[0]
        < BOOTSTRAP_END_INTERVAL_EXCLUSIVE
    )
}

assert len(expected_bootstrap_keys) == 288

# ------------------------------------------------------------
# 2. Canonical JSON fingerprint
# ------------------------------------------------------------

def canonical_json_bytes(value):

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False
    ).encode("utf-8")


def calculate_records_sha256(records):

    return hashlib.sha256(
        canonical_json_bytes(records)
    ).hexdigest()


def validate_timestamp(value):

    parsed = datetime.fromisoformat(value)

    assert parsed.utcoffset() is not None

# ------------------------------------------------------------
# 3. Validate each ledger record against manifest
# ------------------------------------------------------------

def validate_audit_ledger_record(record):

    key = (
        record["interval"],
        record["dataset"]
    )

    assert key in manifest_by_key, (
        f"Unknown manifest key: {key}"
    )

    row = manifest_by_key[key]

    assert record["manifest_sha256"] == (
        EXPECTED_MANIFEST_SHA256
    )

    assert record["validation_version"] == (
        VALIDATION_VERSION
    )

    assert record["status"] == "VERIFIED"

    assert record["source_url"] == row["url"]

    assert record["archive_path"] == str(
        archive_path(row)
    )

    assert int(record["expected_bytes"]) == int(
        row["bytes"]
    )

    assert int(record["actual_bytes"]) == int(
        row["bytes"]
    )

    expected_md5 = row["md5"].lower()

    assert record["expected_md5"] == expected_md5
    assert record["actual_md5"] == expected_md5

    expected_member = (
        row["interval"]
        + SUFFIXES[row["dataset"]][:-4]
    )

    assert record["archive_member"] == expected_member

    assert type(record["expanded_bytes"]) is int

    assert (
        0 < record["expanded_bytes"]
        <= MAX_EXPANDED_BYTES[row["dataset"]]
    )

    assert record["error"] is None

    validate_timestamp(record["verified_at_utc"])

    return key

# ------------------------------------------------------------
# 4. Common ledger document validation
# ------------------------------------------------------------

def validate_document_records(document):

    assert document["ledger_schema_version"] == (
        LEDGER_SCHEMA_VERSION
    )

    assert document["manifest_sha256"] == (
        EXPECTED_MANIFEST_SHA256
    )

    assert document["validation_version"] == (
        VALIDATION_VERSION
    )

    records = document["records"]

    assert isinstance(records, list)
    assert len(records) > 0

    assert len(records) == document["record_count"]

    assert calculate_records_sha256(records) == (
        document["records_sha256"]
    )

    keys = [
        validate_audit_ledger_record(record)
        for record in records
    ]

    assert len(keys) == len(set(keys)), (
        "Duplicate keys within ledger document."
    )

    verified_bytes = sum(
        int(record["actual_bytes"])
        for record in records
    )

    assert verified_bytes == document["verified_bytes"]

    validate_timestamp(document["created_at_utc"])

    return records, keys

# ------------------------------------------------------------
# 5. Independently verify bootstrap ledger
# ------------------------------------------------------------

bootstrap_payload = BOOTSTRAP_PATH.read_bytes()

actual_bootstrap_sha256 = hashlib.sha256(
    bootstrap_payload
).hexdigest()

assert actual_bootstrap_sha256 == (
    EXPECTED_BOOTSTRAP_SHA256
)

bootstrap_document = json.loads(bootstrap_payload)

assert bootstrap_document["segment_type"] == "BOOTSTRAP"

assert bootstrap_document["coverage_start"] == (
    BOOTSTRAP_START_INTERVAL
)

assert bootstrap_document["coverage_end_exclusive"] == (
    BOOTSTRAP_END_INTERVAL_EXCLUSIVE
)

bootstrap_records, bootstrap_keys = (
    validate_document_records(bootstrap_document)
)

assert len(bootstrap_records) == (
    EXPECTED_BOOTSTRAP_RECORDS
)

assert set(bootstrap_keys) == expected_bootstrap_keys

assert bootstrap_document["verified_bytes"] == (
    EXPECTED_BOOTSTRAP_BYTES
)

print("=== Bootstrap Ledger Audit ===")
print("Bootstrap SHA-256:", actual_bootstrap_sha256)
print("Bootstrap records:", len(bootstrap_records))
print(
    "Bootstrap bytes:",
    bootstrap_document["verified_bytes"]
)
print("Bootstrap audit: PASS")

# ------------------------------------------------------------
# 6. Read-only incremental segment validation
# ------------------------------------------------------------

def audit_incremental_segment(path):

    try:

        payload = path.read_bytes()
        document = json.loads(payload)

        assert document["segment_type"] == "INCREMENTAL"

        assert document["bootstrap_sha256"] == (
            EXPECTED_BOOTSTRAP_SHA256
        )

        records, keys = validate_document_records(
            document
        )

        assert (
            0 < len(records)
            <= EXPECTED_SEGMENT_SIZE
        )

        assert not (
            set(keys) & expected_bootstrap_keys
        ), "Incremental segment overlaps bootstrap."

        run_id = document["run_id"]
        segment_number = document["segment_number"]

        assert isinstance(run_id, str)
        assert run_id

        assert type(segment_number) is int
        assert segment_number > 0

        expected_filename = (
            f"segment_{run_id}_"
            f"{segment_number:06d}.json"
        )

        assert path.name == expected_filename

        return {
            "path": str(path),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "segment_id": (run_id, segment_number),
            "records": records,
            "keys": keys
        }

    except Exception as exc:

        raise RuntimeError(
            f"Invalid ledger segment: {path.name} | "
            f"{type(exc).__name__}: {exc}"
        ) from exc

# ------------------------------------------------------------
# 7. Discover ledger files
# ------------------------------------------------------------

segment_paths = sorted(
    LEDGER_ROOT.glob("segment_*.json")
)

assert len(segment_paths) > 0

expected_ledger_paths = {
    str(BOOTSTRAP_PATH)
} | {
    str(path) for path in segment_paths
}

unexpected_ledger_entries = sorted(
    str(path)
    for path in LEDGER_ROOT.iterdir()
    if str(path) not in expected_ledger_paths
)

print("\n=== Ledger Inventory ===")

print("Incremental segments found:", len(segment_paths))

print(
    "Expected segment count:",
    EXPECTED_INCREMENTAL_SEGMENTS
)

print(
    "Unexpected ledger entries:",
    len(unexpected_ledger_entries)
)

if unexpected_ledger_entries:
    print(unexpected_ledger_entries[:20])

assert not unexpected_ledger_entries

# ------------------------------------------------------------
# 8. Parallel ledger validation
#
# Workers only read and validate JSON.
# Main thread merges records and checks duplicates.
# ------------------------------------------------------------

audited_ledger = dict(
    zip(bootstrap_keys, bootstrap_records)
)

seen_segment_ids = set()
segment_fingerprints = {}
segment_size_counts = Counter()

segment_count = 0
incremental_record_count = 0

print("\n=== Incremental Ledger Audit ===")

with ThreadPoolExecutor(
    max_workers=LEDGER_AUDIT_WORKERS
) as executor:

    for result in executor.map(
        audit_incremental_segment,
        segment_paths
    ):

        segment_id = result["segment_id"]

        assert segment_id not in seen_segment_ids, (
            f"Duplicate segment identity: {segment_id}"
        )

        seen_segment_ids.add(segment_id)

        segment_fingerprints[result["path"]] = (
            result["sha256"]
        )

        for key, record in zip(
            result["keys"],
            result["records"]
        ):

            assert key not in audited_ledger, (
                f"Duplicate ledger key: {key}"
            )

            audited_ledger[key] = record

        record_count = len(result["records"])

        segment_size_counts[record_count] += 1

        incremental_record_count += record_count
        segment_count += 1

        if (
            segment_count % 100 == 0
            or segment_count == len(segment_paths)
        ):

            print(
                f"[{segment_count}/{len(segment_paths)}] "
                f"Ledger records: {len(audited_ledger):,} | "
                f"Elapsed: "
                f"{time.monotonic() - ledger_started:.1f}s"
            )

# ------------------------------------------------------------
# 9. Verify complete ledger coverage
# ------------------------------------------------------------

ledger_keys = set(audited_ledger)
manifest_keys = set(manifest_by_key)

missing_ledger_keys = manifest_keys - ledger_keys
unexpected_ledger_keys = ledger_keys - manifest_keys

verified_ledger_bytes = sum(
    int(record["actual_bytes"])
    for record in audited_ledger.values()
)

interval_counts = Counter(
    interval
    for interval, dataset in ledger_keys
)

day_counts = Counter(
    interval[:8]
    for interval, dataset in ledger_keys
)

complete_intervals = sum(
    count == len(DATASETS)
    for count in interval_counts.values()
)

partial_intervals = sum(
    0 < count < len(DATASETS)
    for count in interval_counts.values()
)

complete_days = sum(
    count == 288
    for count in day_counts.values()
)

partial_days = sum(
    0 < count < 288
    for count in day_counts.values()
)

# ------------------------------------------------------------
# 10. Dataset-level ledger summary
# ------------------------------------------------------------

ledger_summary_records = []

for dataset in DATASETS:

    records = [
        record
        for key, record in audited_ledger.items()
        if key[1] == dataset
    ]

    ledger_summary_records.append({
        "dataset": dataset,
        "registered_archives": len(records),
        "expected_archives": EXPECTED_INTERVALS,
        "registered_bytes": sum(
            int(record["actual_bytes"])
            for record in records
        ),
        "expected_bytes": EXPECTED_DATASET_BYTES[dataset],
        "recorded_expanded_bytes": sum(
            record["expanded_bytes"]
            for record in records
        )
    })

ledger_summary_df = pd.DataFrame(
    ledger_summary_records
)

print("\n=== Ledger Dataset Summary ===")
display(ledger_summary_df)

# ------------------------------------------------------------
# 11. Report results before final assertions
# ------------------------------------------------------------

print("\n=== Persistent Ledger Audit Summary ===")

print("Bootstrap records:", len(bootstrap_records))
print("Incremental segments:", segment_count)
print("Incremental records:", incremental_record_count)

print(
    "Segment size distribution:",
    dict(sorted(segment_size_counts.items()))
)

print("Total ledger records:", len(audited_ledger))
print("Expected ledger records:", EXPECTED_ARCHIVES)
print("Ledger bytes:", verified_ledger_bytes)
print("Expected bytes:", EXPECTED_TOTAL_BYTES)

print("Duplicate ledger keys:", 0)
print("Missing ledger keys:", len(missing_ledger_keys))
print("Unexpected ledger keys:", len(unexpected_ledger_keys))

print("Complete intervals:", complete_intervals)
print("Partial intervals:", partial_intervals)
print("Complete days:", complete_days)
print("Partial days:", partial_days)

if missing_ledger_keys:
    print(
        "Missing key examples:",
        sorted(missing_ledger_keys)[:20]
    )

if unexpected_ledger_keys:
    print(
        "Unexpected key examples:",
        sorted(unexpected_ledger_keys)[:20]
    )

# ------------------------------------------------------------
# 12. Final fail-closed checks
# ------------------------------------------------------------

assert not missing_ledger_keys
assert not unexpected_ledger_keys

assert len(audited_ledger) == EXPECTED_ARCHIVES

assert incremental_record_count == (
    EXPECTED_ARCHIVES - EXPECTED_BOOTSTRAP_RECORDS
)

assert verified_ledger_bytes == EXPECTED_TOTAL_BYTES
assert complete_intervals == EXPECTED_INTERVALS
assert partial_intervals == 0
assert complete_days == EXPECTED_DAYS
assert partial_days == 0

assert (
    ledger_summary_df["registered_archives"]
    == ledger_summary_df["expected_archives"]
).all()

assert (
    ledger_summary_df["registered_bytes"]
    == ledger_summary_df["expected_bytes"]
).all()

# Make sure no new segment appeared during the audit.

assert sorted(LEDGER_ROOT.glob("segment_*.json")) == (
    segment_paths
), "Ledger inventory changed during audit."

# Verify immutable references again.

assert file_sha256(MANIFEST_PATH) == (
    EXPECTED_MANIFEST_SHA256
)

assert file_sha256(BOOTSTRAP_PATH) == (
    EXPECTED_BOOTSTRAP_SHA256
)

# Retain a fingerprint of the audited ledger inventory.

LEDGER_INVENTORY_SHA256 = hashlib.sha256(
    canonical_json_bytes({
        "bootstrap_sha256": actual_bootstrap_sha256,
        "segments": segment_fingerprints
    })
).hexdigest()

assert not any([
    AUTHORIZE_DOWNLOAD,
    AUTHORIZE_ARCHIVE_MODIFICATION,
    AUTHORIZE_LEDGER_MODIFICATION,
    AUTHORIZE_AUDIT_WRITE,
    AUTHORIZE_BRONZE_INGESTION
])

LEDGER_AUDIT_PASSED = True

print("\n=== Final Ledger Audit Result ===")

print("Ledger inventory SHA-256:", LEDGER_INVENTORY_SHA256)

print("Manifest-to-ledger reconciliation: PASS")
print("Ledger record fingerprints: PASS")
print("Ledger coverage verification: PASS")

print("No HTTP requests performed.")
print("No downloads performed.")
print("No persistent writes performed.")
print("No existing archives modified.")
print("No existing ledger records modified.")
print("No Bronze or Silver tables modified.")

print(
    "Elapsed seconds:",
    round(time.monotonic() - ledger_started, 2)
)

print("LEDGER_AUDIT_PASSED:", LEDGER_AUDIT_PASSED)
print("Cell 2 status: PASS")


# COMMAND ----------


# ============================================================
# Step 6A — Historical Raw Final Audit
# Cell 3 — Physical Archive Completeness Audit
# ============================================================

import os
import stat
import time

from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

physical_started = time.monotonic()

PHYSICAL_AUDIT_PASSED = False

# ------------------------------------------------------------
# 1. Prerequisite and authorization checks
# ------------------------------------------------------------

assert AUDIT_PREFLIGHT_PASSED is True
assert LEDGER_AUDIT_PASSED is True

assert not any([
    AUTHORIZE_DOWNLOAD,
    AUTHORIZE_ARCHIVE_MODIFICATION,
    AUTHORIZE_LEDGER_MODIFICATION,
    AUTHORIZE_AUDIT_WRITE,
    AUTHORIZE_BRONZE_INGESTION
])

assert len(audited_ledger) == EXPECTED_ARCHIVES
assert set(audited_ledger) == set(manifest_by_key)

PHYSICAL_AUDIT_WORKERS = 4

EXPECTED_LEDGER_INVENTORY_SHA256 = (
    "43f60341bfea2c75b80046d7b6422d276"
    "721a077fa59df64812b4b4a4699f512"
)

assert LEDGER_INVENTORY_SHA256 == (
    EXPECTED_LEDGER_INVENTORY_SHA256
)

# ------------------------------------------------------------
# 2. Construct expected physical archive inventory
# ------------------------------------------------------------

expected_physical = {}

for key, row in manifest_by_key.items():

    path = str(archive_path(row))
    ledger_record = audited_ledger[key]

    assert ledger_record["archive_path"] == path

    assert int(ledger_record["actual_bytes"]) == (
        int(row["bytes"])
    )

    assert path not in expected_physical

    expected_physical[path] = {
        "interval": key[0],
        "dataset": key[1],
        "expected_bytes": int(row["bytes"])
    }

assert len(expected_physical) == EXPECTED_ARCHIVES

expected_days = sorted({
    row["interval"][:8]
    for row in manifest_records
})

assert len(expected_days) == EXPECTED_DAYS

expected_year_dirs = set()
expected_month_dirs = set()
expected_day_dirs = set()
expected_interval_dirs = set()

for row in manifest_records:

    ts = row["interval"]

    year_dir = ARCHIVE_ROOT / ts[:4]
    month_dir = year_dir / ts[4:6]
    day_dir = month_dir / ts[6:8]
    interval_dir = day_dir / ts

    expected_year_dirs.add(str(year_dir))
    expected_month_dirs.add(str(month_dir))
    expected_day_dirs.add(str(day_dir))
    expected_interval_dirs.add(str(interval_dir))

assert len(expected_interval_dirs) == EXPECTED_INTERVALS

print("=== Expected Physical Inventory ===")
print("Expected years:", len(expected_year_dirs))
print("Expected months:", len(expected_month_dirs))
print("Expected days:", len(expected_day_dirs))
print("Expected interval dirs:", len(expected_interval_dirs))
print("Expected ZIP files:", len(expected_physical))

# ------------------------------------------------------------
# 3. Strict directory inventory helpers
# ------------------------------------------------------------

def inspect_directory_level(parent, expected_paths):

    discovered = set()
    issues = []

    try:

        with os.scandir(parent) as entries:

            for entry in entries:

                path = str(Path(entry.path))

                if entry.is_symlink():

                    issues.append({
                        "path": path,
                        "issue": "UNEXPECTED_SYMLINK"
                    })

                elif entry.is_dir(follow_symlinks=False):

                    discovered.add(path)

                    if path not in expected_paths:

                        issues.append({
                            "path": path,
                            "issue": "UNEXPECTED_DIRECTORY"
                        })

                else:

                    issues.append({
                        "path": path,
                        "issue": "UNEXPECTED_ENTRY"
                    })

    except OSError as exc:

        issues.append({
            "path": str(parent),
            "issue": "DIRECTORY_ACCESS_ERROR",
            "error": str(exc)
        })

    for path in sorted(expected_paths - discovered):

        issues.append({
            "path": path,
            "issue": "MISSING_DIRECTORY"
        })

    return discovered, issues


# ------------------------------------------------------------
# 4. Audit year, month and day directory layout
# ------------------------------------------------------------

directory_issues = []

actual_year_dirs, issues = inspect_directory_level(
    ARCHIVE_ROOT,
    expected_year_dirs
)

directory_issues.extend(issues)

actual_month_dirs = set()

for year_dir in sorted(
    actual_year_dirs & expected_year_dirs
):

    expected_children = {
        path for path in expected_month_dirs
        if str(Path(path).parent) == year_dir
    }

    discovered, issues = inspect_directory_level(
        year_dir,
        expected_children
    )

    actual_month_dirs.update(discovered)
    directory_issues.extend(issues)

actual_day_dirs = set()

for month_dir in sorted(
    actual_month_dirs & expected_month_dirs
):

    expected_children = {
        path for path in expected_day_dirs
        if str(Path(path).parent) == month_dir
    }

    discovered, issues = inspect_directory_level(
        month_dir,
        expected_children
    )

    actual_day_dirs.update(discovered)
    directory_issues.extend(issues)

print("\n=== Top-Level Directory Audit ===")
print("Actual years:", len(actual_year_dirs))
print("Actual months:", len(actual_month_dirs))
print("Actual days:", len(actual_day_dirs))
print("Directory issues:", len(directory_issues))

if directory_issues:
    print(directory_issues[:20])

assert not directory_issues

# ------------------------------------------------------------
# 5. Build daily audit assignments
# ------------------------------------------------------------

expected_intervals_by_day = {}

for interval_dir in expected_interval_dirs:

    day_dir = str(Path(interval_dir).parent)

    expected_intervals_by_day.setdefault(
        day_dir, set()
    ).add(interval_dir)

assert len(expected_intervals_by_day) == EXPECTED_DAYS

for day_dir, paths in expected_intervals_by_day.items():
    assert len(paths) == 96

daily_assignments = sorted(
    expected_intervals_by_day.items()
)

# ------------------------------------------------------------
# 6. Read-only daily physical archive audit
# ------------------------------------------------------------

def audit_physical_day(assignment):

    day_dir, expected_child_dirs = assignment

    actual_interval_dirs, issues = (
        inspect_directory_level(
            day_dir,
            expected_child_dirs
        )
    )

    files = {}
    part_files = []
    unexpected_files = []

    for interval_dir in sorted(
        actual_interval_dirs & expected_child_dirs
    ):

        try:

            with os.scandir(interval_dir) as entries:

                for entry in entries:

                    path = str(Path(entry.path))

                    if entry.name.endswith(".part"):

                        part_files.append(path)
                        continue

                    if entry.is_symlink():

                        issues.append({
                            "path": path,
                            "issue": "UNEXPECTED_SYMLINK"
                        })

                        continue

                    if not entry.is_file(
                        follow_symlinks=False
                    ):

                        issues.append({
                            "path": path,
                            "issue": "UNEXPECTED_ENTRY"
                        })

                        continue

                    if path not in expected_physical:

                        unexpected_files.append(path)
                        continue

                    try:

                        metadata = entry.stat(
                            follow_symlinks=False
                        )

                        assert stat.S_ISREG(
                            metadata.st_mode
                        )

                        files[path] = {
                            "actual_bytes": metadata.st_size,
                            "mtime_ns": metadata.st_mtime_ns
                        }

                    except (OSError, AssertionError) as exc:

                        issues.append({
                            "path": path,
                            "issue": "FILE_ACCESS_ERROR",
                            "error": str(exc)
                        })

        except OSError as exc:

            issues.append({
                "path": interval_dir,
                "issue": "DIRECTORY_ACCESS_ERROR",
                "error": str(exc)
            })

    return {
        "day_dir": day_dir,
        "interval_dirs": actual_interval_dirs,
        "files": files,
        "issues": issues,
        "part_files": part_files,
        "unexpected_files": unexpected_files
    }

# ------------------------------------------------------------
# 7. Execute parallel physical archive inventory
# ------------------------------------------------------------

physical_inventory = {}
physical_issues = []
remaining_part_files = []
unexpected_physical_files = []
actual_interval_directory_paths = set()

completed_day_audits = 0

print("\n=== Physical Archive Inventory Audit ===")

with ThreadPoolExecutor(
    max_workers=PHYSICAL_AUDIT_WORKERS
) as executor:

    for result in executor.map(
        audit_physical_day,
        daily_assignments
    ):

        actual_interval_directory_paths.update(
            result["interval_dirs"]
        )

        physical_issues.extend(result["issues"])
        remaining_part_files.extend(result["part_files"])

        unexpected_physical_files.extend(
            result["unexpected_files"]
        )

        for path, metadata in result["files"].items():

            assert path not in physical_inventory, (
                f"Duplicate physical path: {path}"
            )

            physical_inventory[path] = metadata

        completed_day_audits += 1

        if (
            completed_day_audits % 5 == 0
            or completed_day_audits == EXPECTED_DAYS
        ):

            print(
                f"[{completed_day_audits}/{EXPECTED_DAYS}] "
                f"Files discovered: "
                f"{len(physical_inventory):,} | "
                f"Elapsed: "
                f"{time.monotonic() - physical_started:.1f}s"
            )

# ------------------------------------------------------------
# 8. Reconcile physical files with manifest and ledger
# ------------------------------------------------------------

actual_paths = set(physical_inventory)
expected_paths = set(expected_physical)

ledger_paths = {
    record["archive_path"]
    for record in audited_ledger.values()
}

missing_physical_files = sorted(
    expected_paths - actual_paths
)

all_unexpected_files = sorted(
    set(unexpected_physical_files)
    | (actual_paths - expected_paths)
)

unregistered_physical_files = sorted(
    (actual_paths - ledger_paths)
    | {
        path for path in all_unexpected_files
        if path.endswith(".zip")
    }
)

missing_interval_dirs = sorted(
    expected_interval_dirs
    - actual_interval_directory_paths
)

unexpected_interval_dirs = sorted(
    actual_interval_directory_paths
    - expected_interval_dirs
)

size_mismatches = []

for path in sorted(actual_paths & expected_paths):

    actual_size = physical_inventory[path]["actual_bytes"]

    expected_size = expected_physical[path][
        "expected_bytes"
    ]

    if actual_size != expected_size:

        size_mismatches.append({
            "path": path,
            "actual_bytes": actual_size,
            "expected_bytes": expected_size
        })

physical_total_bytes = sum(
    item["actual_bytes"]
    for item in physical_inventory.values()
)

# ------------------------------------------------------------
# 9. Calculate physical coverage
# ------------------------------------------------------------

size_matched_paths = {
    path for path in actual_paths & expected_paths
    if (
        physical_inventory[path]["actual_bytes"]
        == expected_physical[path]["expected_bytes"]
    )
}

physical_interval_counts = Counter(
    expected_physical[path]["interval"]
    for path in size_matched_paths
)

physical_day_counts = Counter(
    expected_physical[path]["interval"][:8]
    for path in size_matched_paths
)

physical_complete_intervals = sum(
    count == 3
    for count in physical_interval_counts.values()
)

physical_partial_intervals = sum(
    0 < count < 3
    for count in physical_interval_counts.values()
)

physical_complete_days = sum(
    count == 288
    for count in physical_day_counts.values()
)

physical_partial_days = sum(
    0 < count < 288
    for count in physical_day_counts.values()
)

# ------------------------------------------------------------
# 10. Dataset-level physical summary
# ------------------------------------------------------------

physical_summary_records = []

for dataset in DATASETS:

    dataset_paths = [
        path for path in actual_paths & expected_paths
        if expected_physical[path]["dataset"] == dataset
    ]

    actual_bytes = sum(
        physical_inventory[path]["actual_bytes"]
        for path in dataset_paths
    )

    size_matched_count = sum(
        path in size_matched_paths
        for path in dataset_paths
    )

    physical_summary_records.append({
        "dataset": dataset,
        "expected_archives": EXPECTED_INTERVALS,
        "present_archives": len(dataset_paths),
        "size_matched_archives": size_matched_count,
        "missing_archives": (
            EXPECTED_INTERVALS - len(dataset_paths)
        ),
        "expected_bytes": EXPECTED_DATASET_BYTES[dataset],
        "actual_bytes": actual_bytes,
        "actual_gb": actual_bytes / 1e9
    })

physical_summary_df = pd.DataFrame(
    physical_summary_records
)

print("\n=== Physical Dataset Summary ===")
display(physical_summary_df)

# ------------------------------------------------------------
# 11. Final physical reconciliation report
# ------------------------------------------------------------

print("\n=== Physical Archive Audit Summary ===")

print("Manifest archives:", len(expected_physical))
print("Ledger archives:", len(ledger_paths))
print("Present expected archives:", len(actual_paths))
print("Size-matched archives:", len(size_matched_paths))
print("Total physical bytes:", physical_total_bytes)
print("Total physical GB:", physical_total_bytes / 1e9)

print("Missing archives:", len(missing_physical_files))
print("Unexpected files:", len(all_unexpected_files))
print("Unregistered archives:", len(unregistered_physical_files))
print("Size mismatches:", len(size_mismatches))
print("Remaining .part files:", len(remaining_part_files))
print("Directory/file issues:", len(physical_issues))

print("Missing interval directories:", len(missing_interval_dirs))
print("Unexpected interval directories:", len(unexpected_interval_dirs))

print("Complete intervals:", physical_complete_intervals)
print("Partial intervals:", physical_partial_intervals)
print("Complete days:", physical_complete_days)
print("Partial days:", physical_partial_days)

issue_groups = {
    "Missing archives": missing_physical_files,
    "Unexpected files": all_unexpected_files,
    "Unregistered archives": unregistered_physical_files,
    "Size mismatches": size_mismatches,
    "Temporary files": remaining_part_files,
    "Physical issues": physical_issues,
    "Missing interval directories": missing_interval_dirs,
    "Unexpected interval directories": unexpected_interval_dirs
}

for label, issues in issue_groups.items():

    if issues:

        print(f"\n{label} — first 20:")
        print(issues[:20])

# ------------------------------------------------------------
# 12. Fail-closed validation
# ------------------------------------------------------------

assert not missing_physical_files
assert not all_unexpected_files
assert not unregistered_physical_files
assert not size_mismatches
assert not remaining_part_files
assert not physical_issues
assert not missing_interval_dirs
assert not unexpected_interval_dirs

assert actual_paths == expected_paths == ledger_paths

assert len(physical_inventory) == EXPECTED_ARCHIVES
assert len(size_matched_paths) == EXPECTED_ARCHIVES

assert physical_total_bytes == EXPECTED_TOTAL_BYTES

assert physical_complete_intervals == EXPECTED_INTERVALS
assert physical_partial_intervals == 0

assert physical_complete_days == EXPECTED_DAYS
assert physical_partial_days == 0

assert (
    physical_summary_df["expected_bytes"]
    == physical_summary_df["actual_bytes"]
).all()

assert file_sha256(MANIFEST_PATH) == (
    EXPECTED_MANIFEST_SHA256
)

assert file_sha256(BOOTSTRAP_PATH) == (
    EXPECTED_BOOTSTRAP_SHA256
)

assert sorted(LEDGER_ROOT.glob("segment_*.json")) == (
    segment_paths
)

# Inventory fingerprint includes file size and modification time.
# This is not a content checksum.

PHYSICAL_INVENTORY_SHA256 = hashlib.sha256(
    canonical_json_bytes(physical_inventory)
).hexdigest()

assert not any([
    AUTHORIZE_DOWNLOAD,
    AUTHORIZE_ARCHIVE_MODIFICATION,
    AUTHORIZE_LEDGER_MODIFICATION,
    AUTHORIZE_AUDIT_WRITE,
    AUTHORIZE_BRONZE_INGESTION
])

PHYSICAL_AUDIT_PASSED = True

print("\n=== Final Physical Audit Result ===")

print(
    "Physical inventory SHA-256:",
    PHYSICAL_INVENTORY_SHA256
)

print("Manifest-to-ledger-to-physical reconciliation: PASS")
print("Physical file presence verification: PASS")
print("Physical file size verification: PASS")
print("Physical temporal coverage: PASS")

print("No archive contents decompressed.")
print("No HTTP requests performed.")
print("No downloads performed.")
print("No persistent writes performed.")
print("No existing archives modified.")
print("No existing ledger records modified.")
print("No Bronze or Silver tables modified.")

print(
    "Elapsed seconds:",
    round(time.monotonic() - physical_started, 2)
)

print("PHYSICAL_AUDIT_PASSED:", PHYSICAL_AUDIT_PASSED)
print("Cell 3 status: PASS")


# COMMAND ----------


# ============================================================
# Step 6B — Historical Raw Final Audit
# Cell 4 — Full Archive Integrity Audit Functions
# ============================================================

import io
import os
import stat
import zipfile
import hashlib
import time

from collections import Counter
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

integrity_started = time.monotonic()

INTEGRITY_FUNCTIONS_READY = False

# ------------------------------------------------------------
# 1. Prerequisites and authorization
# ------------------------------------------------------------

assert AUDIT_PREFLIGHT_PASSED is True
assert LEDGER_AUDIT_PASSED is True
assert PHYSICAL_AUDIT_PASSED is True

assert not any([
    AUTHORIZE_DOWNLOAD,
    AUTHORIZE_ARCHIVE_MODIFICATION,
    AUTHORIZE_LEDGER_MODIFICATION,
    AUTHORIZE_AUDIT_WRITE,
    AUTHORIZE_BRONZE_INGESTION
])

assert len(manifest_by_key) == EXPECTED_ARCHIVES
assert len(audited_ledger) == EXPECTED_ARCHIVES
assert len(physical_inventory) == EXPECTED_ARCHIVES

EXPECTED_PHYSICAL_INVENTORY_SHA256 = (
    "71cdf85fd96eda3b860c63dc8aa184555"
    "d81fa06234ca2534be33b091072f24e"
)

assert PHYSICAL_INVENTORY_SHA256 == (
    EXPECTED_PHYSICAL_INVENTORY_SHA256
)

INTEGRITY_AUDIT_VERSION = "gdelt_final_integrity_v1.1"

INTEGRITY_AUDIT_WORKERS = 4

MAX_COMPRESSED_BYTES = {
    "events": 32 * 1024**2,
    "mentions": 32 * 1024**2,
    "gkg": 64 * 1024**2
}

MAX_EXPANDED_BYTES = {
    "events": 128 * 1024**2,
    "mentions": 128 * 1024**2,
    "gkg": 256 * 1024**2
}

PILOT_INTERVAL_COUNT = 6

# ------------------------------------------------------------
# 2. Verify limits against complete manifest and ledger
# ------------------------------------------------------------

for key, row in manifest_by_key.items():

    dataset = key[1]

    assert (
        0 < int(row["bytes"])
        <= MAX_COMPRESSED_BYTES[dataset]
    ), f"Compressed size limit exceeded: {key}"

    assert (
        0 < audited_ledger[key]["expanded_bytes"]
        <= MAX_EXPANDED_BYTES[dataset]
    ), f"Expanded size limit exceeded: {key}"

print("=== Full Integrity Audit Configuration ===")
print("Audit version:", INTEGRITY_AUDIT_VERSION)
print("Workers:", INTEGRITY_AUDIT_WORKERS)
print("Manifest SHA-256:", EXPECTED_MANIFEST_SHA256)
print("Ledger inventory SHA-256:", LEDGER_INVENTORY_SHA256)
print("Physical inventory SHA-256:", PHYSICAL_INVENTORY_SHA256)
print("Archive size limit audit: PASS")

# ------------------------------------------------------------
# 3. Metadata validation helper
# ------------------------------------------------------------

def verify_archive_metadata(metadata, expected):

    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("Path is not a regular file.")

    if metadata.st_size != expected["actual_bytes"]:
        raise ValueError("Physical file size changed.")

    if metadata.st_mtime_ns != expected["mtime_ns"]:
        raise ValueError("Physical modification time changed.")

# ------------------------------------------------------------
# 4. Full single-archive integrity audit
#
# No HTTP, persistent writes or Spark operations.
# ------------------------------------------------------------

INTEGRITY_CHECKS = ("metadata_ok", "size_ok", "md5_ok", "zip_structure_ok", "member_name_ok", "crc_ok", "expanded_size_ok")
ACCEPTED_STATUSES = ("VERIFIED", "VERIFIED_WITH_QUALITY_ISSUES")
GKG_COLUMNS = ['GKGRECORDID', 'DATE', 'SourceCollectionIdentifier', 'SourceCommonName', 'DocumentIdentifier', 'Counts', 'V2Counts', 'Themes', 'V2Themes', 'Locations', 'V2Locations', 'Persons', 'V2Persons', 'Organizations', 'V2Organizations', 'V2Tone', 'Dates', 'GCAM', 'SharingImage', 'RelatedImages', 'SocialImageEmbeds', 'SocialVideoEmbeds', 'Quotations', 'AllNames', 'Amounts', 'TranslationInfo', 'Extras']

def inspect_quality_row(content, dataset, line_number):
    columns = content.count(b"\t") + 1
    wrong = columns != EXPECTED_COLUMNS[dataset]
    blank = not content
    errors = []
    try:
        content.decode("utf-8", "strict")
    except UnicodeDecodeError:
        for i, field in enumerate(content.split(b"\t"), 1):
            try:
                field.decode("utf-8", "strict")
            except UnicodeDecodeError as exc:
                errors.append({"column_number": i,
                    "column_name": GKG_COLUMNS[i-1] if dataset == "gkg" and not wrong else f"column_{i}",
                    "error_start": exc.start, "error_end": exc.end,
                    "invalid_bytes_hex": field[exc.start:exc.end].hex(" "),
                    "error_reason": exc.reason})
    if not (wrong or blank or errors):
        return None
    return {"line_number": line_number, "actual_columns": columns,
        "invalid_column": wrong, "blank": blank, "invalid_utf8": bool(errors),
        "row_sha256": hashlib.sha256(content).hexdigest(), "utf8_errors": errors}

def classify_audit(result):
    result["integrity_ok"] = all(result[k] is True for k in INTEGRITY_CHECKS)
    result["quality_ok"] = result["schema_ok"] and result["utf8_ok"]
    if not result["integrity_ok"]:
        return "FAILED_INTEGRITY"
    return "VERIFIED" if result["quality_ok"] else "VERIFIED_WITH_QUALITY_ISSUES"

def audit_one_archive(row):

    started = time.monotonic()

    interval = row["interval"]
    dataset = row["dataset"]
    key = (interval, dataset)

    path = archive_path(row)
    ledger_record = audited_ledger[key]

    expected_bytes = int(row["bytes"])
    expected_md5 = row["md5"].lower()

    expected_member = (
        interval + SUFFIXES[dataset][:-4]
    )

    result = {
        "audit_version": INTEGRITY_AUDIT_VERSION,
        "manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "ledger_inventory_sha256": LEDGER_INVENTORY_SHA256,
        "physical_inventory_sha256": PHYSICAL_INVENTORY_SHA256,
        "interval": interval,
        "dataset": dataset,
        "archive_path": str(path),
        "expected_bytes": expected_bytes,
        "actual_bytes": None,
        "expected_md5": expected_md5,
        "actual_md5": None,
        "archive_sha256": None,
        "archive_member": None,
        "expected_expanded_bytes": ledger_record["expanded_bytes"],
        "actual_expanded_bytes": None,
        "expected_columns": EXPECTED_COLUMNS[dataset],
        "row_count": 0,
        "valid_column_rows": 0,
        "invalid_column_rows": 0,
        "invalid_utf8_rows": 0,
        "blank_rows": 0,
        "column_count_distribution": {},
        "invalid_row_examples": [],
        "metadata_ok": False,
        "size_ok": False,
        "md5_ok": False,
        "zip_structure_ok": False,
        "member_name_ok": False,
        "crc_ok": False,
        "expanded_size_ok": False,
        "schema_ok": False,
        "utf8_ok": False,
        "status": "FAILED_INTEGRITY",
        "integrity_ok": False, "quality_ok": False,
        "quality_issue_rows": 0, "quality_details": [], "affected_columns": {},
        "error": None
    }

    try:

        assert key in manifest_by_key
        assert str(path) in physical_inventory

        expected_metadata = physical_inventory[str(path)]

        # ----------------------------------------------------
        # A. Check source metadata before reading
        # ----------------------------------------------------

        before = path.lstat()

        verify_archive_metadata(
            before,
            expected_metadata
        )

        if expected_bytes > MAX_COMPRESSED_BYTES[dataset]:
            raise ValueError("Compressed size limit exceeded.")

        # ----------------------------------------------------
        # B. Read compressed data once
        # ----------------------------------------------------

        with path.open("rb") as source:

            opened_metadata = os.fstat(source.fileno())

            verify_archive_metadata(
                opened_metadata,
                expected_metadata
            )

            raw = source.read(expected_bytes + 1)

            finished_metadata = os.fstat(source.fileno())

            verify_archive_metadata(
                finished_metadata,
                expected_metadata
            )

        result["actual_bytes"] = len(raw)

        result["size_ok"] = (
            len(raw) == expected_bytes
        )

        if not result["size_ok"]:
            raise ValueError("Compressed size mismatch.")

        # ----------------------------------------------------
        # C. Validate MD5 and calculate SHA-256
        # ----------------------------------------------------

        result["actual_md5"] = hashlib.md5(
            raw
        ).hexdigest()

        result["archive_sha256"] = hashlib.sha256(
            raw
        ).hexdigest()

        result["md5_ok"] = (
            result["actual_md5"] == expected_md5
        )

        if not result["md5_ok"]:
            raise ValueError("MD5 checksum mismatch.")

        # ----------------------------------------------------
        # D. Validate ZIP structure
        # ----------------------------------------------------

        with zipfile.ZipFile(io.BytesIO(raw)) as zf:

            members = zf.infolist()

            if len(members) != 1:
                raise ValueError(
                    "ZIP must contain exactly one member."
                )

            member = members[0]

            if member.is_dir():
                raise ValueError("ZIP member is a directory.")

            if member.flag_bits & 0x1:
                raise ValueError("Encrypted ZIP member.")

            result["zip_structure_ok"] = True
            result["archive_member"] = member.filename

            result["member_name_ok"] = (
                member.filename == expected_member
            )

            if not result["member_name_ok"]:
                raise ValueError("Unexpected ZIP member name.")

            if not (
                0 < member.file_size
                <= MAX_EXPANDED_BYTES[dataset]
            ):
                raise ValueError("Invalid expanded size.")

            if member.file_size != ledger_record["expanded_bytes"]:
                raise ValueError(
                    "ZIP header expanded size differs from ledger."
                )

            # ------------------------------------------------
            # E. Single-pass decompression and row validation
            #
            # Reading successfully to EOF also verifies CRC.
            # ------------------------------------------------

            actual_expanded_bytes = 0

            row_count = 0
            valid_column_rows = 0
            invalid_column_rows = 0
            invalid_utf8_rows = 0
            blank_rows = 0

            column_distribution = Counter()
            invalid_examples = []
            quality_details = []
            affected_columns = Counter()

            with zf.open(member, mode="r") as stream:

                for line in stream:

                    row_count += 1
                    actual_expanded_bytes += len(line)

                    if (
                        actual_expanded_bytes
                        > MAX_EXPANDED_BYTES[dataset]
                    ):
                        raise ValueError(
                            "Expanded byte limit exceeded."
                        )

                    # Remove one LF and optional preceding CR.
                    # Preserve all TSV delimiters and empty fields.

                    content = line

                    if content.endswith(b"\n"):
                        content = content[:-1]

                        if content.endswith(b"\r"):
                            content = content[:-1]

                    columns = content.count(b"\t") + 1

                    column_distribution[columns] += 1

                    if not content:
                        blank_rows += 1

                    if columns == EXPECTED_COLUMNS[dataset]:

                        valid_column_rows += 1

                    else:

                        invalid_column_rows += 1

                        if len(invalid_examples) < 10:

                            invalid_examples.append({
                                "line_number": row_count,
                                "actual_columns": columns,
                                "expected_columns": (
                                    EXPECTED_COLUMNS[dataset]
                                )
                            })

                    issue = inspect_quality_row(content, dataset, row_count)
                    if issue is not None:
                        quality_details.append(issue)
                        invalid_utf8_rows += int(issue["invalid_utf8"])
                        affected_columns.update(e["column_name"] for e in issue["utf8_errors"])

            result["quality_details"] = quality_details
            result["quality_issue_rows"] = len(quality_details)
            result["affected_columns"] = dict(affected_columns)

            # EOF was reached without ZIP CRC exceptions.

            result["crc_ok"] = True

            result["row_count"] = row_count

            result["valid_column_rows"] = (
                valid_column_rows
            )

            result["invalid_column_rows"] = (
                invalid_column_rows
            )

            result["invalid_utf8_rows"] = invalid_utf8_rows

            result["blank_rows"] = blank_rows

            result["actual_expanded_bytes"] = (
                actual_expanded_bytes
            )

            result["column_count_distribution"] = {
                str(columns): count
                for columns, count
                in sorted(column_distribution.items())
            }

            result["invalid_row_examples"] = (
                invalid_examples
            )

            result["expanded_size_ok"] = (
                actual_expanded_bytes
                == member.file_size
                == ledger_record["expanded_bytes"]
            )

            result["schema_ok"] = (
                row_count > 0
                and invalid_column_rows == 0
                and blank_rows == 0
                and valid_column_rows == row_count
            )

            result["utf8_ok"] = (
                invalid_utf8_rows == 0
            )

        # ----------------------------------------------------
        # F. Recheck source metadata after the audit
        # ----------------------------------------------------

        after = path.lstat()

        verify_archive_metadata(
            after,
            expected_metadata
        )

        result["metadata_ok"] = True

        # ----------------------------------------------------
        # G. Final status
        # ----------------------------------------------------

        result["status"] = classify_audit(result)
        if not result["integrity_ok"]:
            result["error"] = "Failed checks: " + ", ".join(k for k in INTEGRITY_CHECKS if not result[k])

    except Exception as exc:
        result["status"] = "FAILED_INTEGRITY"
        result["integrity_ok"] = False
        result["quality_ok"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"

    finally:

        result["audited_at_utc"] = (
            datetime.now(timezone.utc).isoformat()
        )

        result["elapsed_seconds"] = round(
            time.monotonic() - started,
            3
        )

    return result

# ------------------------------------------------------------
# 5. Select reproducible pilot intervals
#
# Spread samples across the full collection period.
# ------------------------------------------------------------

all_intervals = sorted({
    row["interval"]
    for row in manifest_records
})

assert len(all_intervals) == EXPECTED_INTERVALS

pilot_positions = [
    i * (len(all_intervals) - 1)
    // (PILOT_INTERVAL_COUNT - 1)
    for i in range(PILOT_INTERVAL_COUNT)
]

pilot_intervals = [
    all_intervals[position]
    for position in pilot_positions
]

assert len(set(pilot_intervals)) == PILOT_INTERVAL_COUNT

pilot_rows = [
    manifest_by_key[(interval, dataset)]
    for interval in pilot_intervals
    for dataset in DATASETS
]

assert len(pilot_rows) == 18
known = {"20260615081500": (413, 693), "20260615151500": (736, 1526), "20260615163000": (1584, 1698)}
pilot_rows += [manifest_by_key[(i, "gkg")] for i in known]
with ThreadPoolExecutor(max_workers=INTEGRITY_AUDIT_WORKERS) as executor:
    pilot_results = list(executor.map(audit_one_archive, pilot_rows))
pilot_df = pd.DataFrame(pilot_results)
display(pilot_df[["interval", "dataset", "status", "row_count", "integrity_ok", "quality_ok", "quality_issue_rows", "affected_columns", "error"]])
assert len(pilot_results) == 21
for r in pilot_results:
    assert r["integrity_ok"] is True, r
    if r["dataset"] == "gkg" and r["interval"] in known:
        line, count = known[r["interval"]]
        assert r["status"] == "VERIFIED_WITH_QUALITY_ISSUES"
        assert r["row_count"] == count and r["quality_issue_rows"] == r["invalid_utf8_rows"] == 1
        assert r["invalid_column_rows"] == r["blank_rows"] == 0
        assert r["affected_columns"] == {"Extras": 1}
        d = r["quality_details"][0]
        assert d["line_number"] == line
        assert d["utf8_errors"][0]["invalid_bytes_hex"] == "f1"
    else:
        assert r["status"] == "VERIFIED", r
# In-memory regression of the actual row helper and classifier.
normal = b"\t".join([b"a"] * 27)
assert inspect_quality_row(normal, "gkg", 1) is None
assert inspect_quality_row(normal + b"\xf1!", "gkg", 1)["invalid_utf8"]
assert inspect_quality_row(b"a", "gkg", 1)["invalid_column"]
assert inspect_quality_row(b"", "gkg", 1)["blank"]
overlap = inspect_quality_row(b"\xf1!", "gkg", 1)
assert overlap["invalid_column"] and overlap["invalid_utf8"]
base = {k: True for k in INTEGRITY_CHECKS}
for k in INTEGRITY_CHECKS:
    assert classify_audit({**base, k: False, "schema_ok": True, "utf8_ok": True}) == "FAILED_INTEGRITY"
assert classify_audit({**base, "schema_ok": False, "utf8_ok": True}) == "VERIFIED_WITH_QUALITY_ISSUES"
assert classify_audit({**base, "schema_ok": True, "utf8_ok": False}) == "VERIFIED_WITH_QUALITY_ISSUES"
# Exercise actual ZIP CRC detection in memory (stored member, damaged payload).
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
    z.writestr("test", b"unique_payload_123")
raw_test = buf.getvalue()
assert hashlib.md5(raw_test).digest() != hashlib.md5(raw_test.replace(b"unique_payload_123", b"unique_payload_124")).digest()
try:
    with zipfile.ZipFile(io.BytesIO(raw_test.replace(b"unique_payload_123", b"unique_payload_124"))) as z:
        z.read("test")
except zipfile.BadZipFile:
    pass
else:
    raise AssertionError("CRC corruption not detected")
assert not any([AUTHORIZE_DOWNLOAD, AUTHORIZE_ARCHIVE_MODIFICATION, AUTHORIZE_LEDGER_MODIFICATION, AUTHORIZE_AUDIT_WRITE, AUTHORIZE_BRONZE_INGESTION])
INTEGRITY_FUNCTIONS_READY = True
print("Real archive regression: 21/21 integrity PASS; 18 clean, 3 quality issues")
print("Synthetic row / classification / ZIP CRC tests: PASS")
print("No persistent writes performed. Cell 4 v1.1: PASS")


# COMMAND ----------


# ============================================================
# Step 6B — Historical Raw Final Audit
# Cell 5 — Resumable Full Integrity Audit
# ============================================================

import json
import hashlib
import time
import uuid

from datetime import datetime, timezone
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

# ------------------------------------------------------------
# 1. Configuration and authorization
# ------------------------------------------------------------

AUTHORIZE_AUDIT_WRITE = False

AUDIT_ROOT = ROOT / "final_audit_v1_1"

AUDIT_CHECKPOINT_VERSION = "1.1"

MAX_AUDIT_DAYS_PER_RUN = 153
MAX_AUDIT_RUN_SECONDS = 6 * 3600

ARCHIVES_PER_DAY = 288

FULL_INTEGRITY_AUDIT_PASSED = False
AUDIT_PLAN_PASSED = False

assert AUDIT_PREFLIGHT_PASSED is True
assert LEDGER_AUDIT_PASSED is True
assert PHYSICAL_AUDIT_PASSED is True
assert INTEGRITY_FUNCTIONS_READY is True

assert not any([
    AUTHORIZE_DOWNLOAD,
    AUTHORIZE_ARCHIVE_MODIFICATION,
    AUTHORIZE_LEDGER_MODIFICATION,
    AUTHORIZE_BRONZE_INGESTION
])

assert MAX_AUDIT_DAYS_PER_RUN > 0
assert MAX_AUDIT_RUN_SECONDS > 0

audit_started = time.monotonic()

# ------------------------------------------------------------
# 2. Immutable reference fingerprints
# ------------------------------------------------------------

AUDIT_REFERENCE = {
    "checkpoint_version": AUDIT_CHECKPOINT_VERSION,
    "audit_version": INTEGRITY_AUDIT_VERSION,
    "manifest_sha256": EXPECTED_MANIFEST_SHA256,
    "ledger_inventory_sha256": LEDGER_INVENTORY_SHA256,
    "physical_inventory_sha256": PHYSICAL_INVENTORY_SHA256
}

assert file_sha256(MANIFEST_PATH) == (
    EXPECTED_MANIFEST_SHA256
)

assert file_sha256(BOOTSTRAP_PATH) == (
    EXPECTED_BOOTSTRAP_SHA256
)

# ------------------------------------------------------------
# 3. Construct daily audit assignments
# ------------------------------------------------------------

audit_rows_by_day = {}

for row in manifest_records:

    day = row["interval"][:8]

    audit_rows_by_day.setdefault(
        day, []
    ).append(row)

for day, rows in audit_rows_by_day.items():

    rows.sort(
        key=lambda row: (
            row["interval"],
            row["dataset"]
        )
    )

    assert len(rows) == ARCHIVES_PER_DAY

all_audit_days = sorted(audit_rows_by_day)

assert len(all_audit_days) == EXPECTED_DAYS

expected_daily_keys = {
    day: {
        (row["interval"], row["dataset"])
        for row in rows
    }
    for day, rows in audit_rows_by_day.items()
}

# ------------------------------------------------------------
# 4. Validate individual audit results
# ------------------------------------------------------------

REQUIRED_AUDIT_CHECKS = (
    "metadata_ok",
    "size_ok",
    "md5_ok",
    "zip_structure_ok",
    "member_name_ok",
    "crc_ok",
    "expanded_size_ok"
)


def validate_verified_audit_result(result):

    key = (
        result["interval"],
        result["dataset"]
    )

    assert key in manifest_by_key

    row = manifest_by_key[key]
    ledger_record = audited_ledger[key]
    dataset = key[1]

    assert result["audit_version"] == (
        INTEGRITY_AUDIT_VERSION
    )

    assert result["manifest_sha256"] == (
        EXPECTED_MANIFEST_SHA256
    )

    assert result["ledger_inventory_sha256"] == (
        LEDGER_INVENTORY_SHA256
    )

    assert result["physical_inventory_sha256"] == (
        PHYSICAL_INVENTORY_SHA256
    )

    assert result["archive_path"] == str(
        archive_path(row)
    )

    assert result["status"] in ACCEPTED_STATUSES
    assert result["integrity_ok"] is True
    assert result["error"] is None

    assert result["expected_bytes"] == int(
        row["bytes"]
    )

    assert result["actual_bytes"] == int(
        row["bytes"]
    )

    assert result["actual_md5"] == (
        row["md5"].lower()
    )

    assert result["expected_md5"] == (
        row["md5"].lower()
    )

    import re

    assert re.fullmatch(
        r"[0-9a-f]{64}",
        result["archive_sha256"]
    )

    expected_member = (
        key[0] + SUFFIXES[dataset][:-4]
    )

    assert result["archive_member"] == (
        expected_member
    )

    assert result["expected_expanded_bytes"] == (
        ledger_record["expanded_bytes"]
    )

    assert result["actual_expanded_bytes"] == (
        ledger_record["expanded_bytes"]
    )

    assert result["expected_columns"] == (
        EXPECTED_COLUMNS[dataset]
    )

    assert type(result["row_count"]) is int
    assert result["row_count"] > 0

    count = result["row_count"]
    dist = result["column_count_distribution"]
    assert all(str(int(k)) == k and int(k) > 0 and type(v) is int and v > 0 for k,v in dist.items())
    assert sum(dist.values()) == count
    assert result["valid_column_rows"] == dist.get(str(EXPECTED_COLUMNS[dataset]), 0)
    assert result["invalid_column_rows"] == count - result["valid_column_rows"]
    details = result["quality_details"]
    assert len(details) == result["quality_issue_rows"] <= count
    lines = set()
    affected = Counter()
    for d in details:
        line = d["line_number"]
        assert type(line) is int and 1 <= line <= count and line not in lines
        lines.add(line)
        assert re.fullmatch(r"[0-9a-f]{64}", d["row_sha256"])
        assert d["invalid_column"] == (d["actual_columns"] != EXPECTED_COLUMNS[dataset])
        assert d["invalid_utf8"] == bool(d["utf8_errors"])
        assert d["invalid_column"] or d["blank"] or d["invalid_utf8"]
        for e in d["utf8_errors"]:
            assert 1 <= e["column_number"] <= d["actual_columns"]
            assert e["error_end"] > e["error_start"] >= 0
            assert len(bytes.fromhex(e["invalid_bytes_hex"])) == e["error_end"] - e["error_start"]
            affected[e["column_name"]] += 1
    for field, flag in [("invalid_column_rows", "invalid_column"), ("invalid_utf8_rows", "invalid_utf8"), ("blank_rows", "blank")]:
        assert result[field] == sum(d[flag] for d in details)
    assert result["affected_columns"] == dict(affected)
    assert result["schema_ok"] == (result["invalid_column_rows"] == result["blank_rows"] == 0)
    assert result["utf8_ok"] == (result["invalid_utf8_rows"] == 0)
    assert result["quality_ok"] == (not details)
    assert result["status"] == ("VERIFIED" if not details else "VERIFIED_WITH_QUALITY_ISSUES")

    for check in REQUIRED_AUDIT_CHECKS:
        assert result[check] is True, check

    validate_timestamp(
        result["audited_at_utc"]
    )

    return key


# ------------------------------------------------------------
# 5. Daily checkpoint document construction
# ------------------------------------------------------------

def make_daily_checkpoint(day, results):

    assert day in expected_daily_keys

    results = sorted(
        results,
        key=lambda result: (
            result["interval"],
            result["dataset"]
        )
    )

    assert len(results) == ARCHIVES_PER_DAY

    keys = [
        validate_verified_audit_result(result)
        for result in results
    ]

    assert len(keys) == len(set(keys))
    assert set(keys) == expected_daily_keys[day]

    return {
        **AUDIT_REFERENCE,
        "checkpoint_type": "DAILY_VERIFIED",
        "day": day,
        "created_at_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
        "record_count": len(results),
        "total_rows": sum(
            result["row_count"]
            for result in results
        ),
        "compressed_bytes": sum(
            result["actual_bytes"]
            for result in results
        ),
        "expanded_bytes": sum(
            result["actual_expanded_bytes"]
            for result in results
        ),
        "records_sha256": (
            calculate_records_sha256(results)
        ),
        "records": results
    }


# ------------------------------------------------------------
# 6. Validate persisted checkpoint
# ------------------------------------------------------------

def validate_daily_checkpoint(document, day):

    for field, value in AUDIT_REFERENCE.items():
        assert document[field] == value, field

    assert document["checkpoint_type"] == (
        "DAILY_VERIFIED"
    )

    assert document["day"] == day
    assert day in expected_daily_keys

    records = document["records"]

    assert len(records) == ARCHIVES_PER_DAY

    assert document["record_count"] == (
        len(records)
    )

    assert document["records_sha256"] == (
        calculate_records_sha256(records)
    )

    keys = [
        validate_verified_audit_result(record)
        for record in records
    ]

    assert len(keys) == len(set(keys))
    assert set(keys) == expected_daily_keys[day]

    assert document["total_rows"] == sum(
        record["row_count"]
        for record in records
    )

    assert document["compressed_bytes"] == sum(
        record["actual_bytes"]
        for record in records
    )

    assert document["expanded_bytes"] == sum(
        record["actual_expanded_bytes"]
        for record in records
    )

    validate_timestamp(
        document["created_at_utc"]
    )

    return dict(zip(keys, records))


# ------------------------------------------------------------
# 7. Persistent checkpoint paths and exclusive writes
# ------------------------------------------------------------

def checkpoint_path(day):

    assert day in expected_daily_keys

    return AUDIT_ROOT / f"day_{day}.json"


def persist_audit_document(path, document):

    assert AUTHORIZE_AUDIT_WRITE is True

    assert not any([
        AUTHORIZE_DOWNLOAD,
        AUTHORIZE_ARCHIVE_MODIFICATION,
        AUTHORIZE_LEDGER_MODIFICATION,
        AUTHORIZE_BRONZE_INGESTION
    ])

    assert path.parent == AUDIT_ROOT

    payload = canonical_json_bytes(document)

    # Exclusive creation: never overwrite a checkpoint.

    with path.open("xb") as output:

        written = output.write(payload)

        assert written == len(payload)

    # Independent readback.

    readback = path.read_bytes()

    assert readback == payload
    assert json.loads(readback) == document

    return hashlib.sha256(readback).hexdigest()


# ------------------------------------------------------------
# 8. Restore previously verified daily checkpoints
# ------------------------------------------------------------

def load_existing_audit_checkpoints():

    restored = {}
    completed_days = set()
    checkpoint_hashes = {}

    if not AUDIT_ROOT.exists():

        return (
            restored,
            completed_days,
            checkpoint_hashes
        )

    assert AUDIT_ROOT.is_dir()

    for path in sorted(AUDIT_ROOT.iterdir()):

        assert not path.is_symlink()

        if path.name.startswith("failure_"):

            raise RuntimeError(
                "Unresolved audit failure report: "
                + str(path)
            )

        assert path.is_file()

        assert path.name.startswith("day_")
        assert path.name.endswith(".json")

        day = path.name[4:-5]

        assert day in expected_daily_keys
        assert path == checkpoint_path(day)

        payload = path.read_bytes()
        document = json.loads(payload)

        records = validate_daily_checkpoint(
            document,
            day
        )

        assert not (
            set(records) & set(restored)
        ), "Duplicate checkpoint archive keys."

        restored.update(records)

        completed_days.add(day)

        checkpoint_hashes[day] = (
            hashlib.sha256(payload).hexdigest()
        )

    return (
        restored,
        completed_days,
        checkpoint_hashes
    )


# ------------------------------------------------------------
# 9. Build execution plan
# ------------------------------------------------------------

(
    verified_audit_records,
    completed_audit_days,
    audit_checkpoint_hashes
) = load_existing_audit_checkpoints()

pending_audit_days = [
    day for day in all_audit_days
    if day not in completed_audit_days
]

planned_audit_days = pending_audit_days[
    :MAX_AUDIT_DAYS_PER_RUN
]

restored_bytes = sum(
    record["actual_bytes"]
    for record in verified_audit_records.values()
)

restored_rows = sum(
    record["row_count"]
    for record in verified_audit_records.values()
)

planned_bytes = sum(
    int(row["bytes"])
    for day in planned_audit_days
    for row in audit_rows_by_day[day]
)

assert len(verified_audit_records) == (
    len(completed_audit_days) * ARCHIVES_PER_DAY
)

assert len(pending_audit_days) + len(
    completed_audit_days
) == EXPECTED_DAYS

print("=== Full Integrity Audit Plan ===")

print("Audit directory:", AUDIT_ROOT)
print("Audit directory exists:", AUDIT_ROOT.exists())

print("Expected days:", EXPECTED_DAYS)

print(
    "Previously verified days:",
    len(completed_audit_days)
)

print(
    "Previously verified archives:",
    len(verified_audit_records)
)

print("Previously verified rows:", restored_rows)
print("Previously verified GB:", restored_bytes / 1e9)

print("Pending days:", len(pending_audit_days))

print(
    "Pending archives:",
    EXPECTED_ARCHIVES - len(verified_audit_records)
)

print("Planned audit days:", len(planned_audit_days))

print(
    "Planned audit archives:",
    len(planned_audit_days) * ARCHIVES_PER_DAY
)

print("Planned compressed GB:", planned_bytes / 1e9)

print("Workers:", INTEGRITY_AUDIT_WORKERS)
print("Checkpoint archives:", ARCHIVES_PER_DAY)
print("Audit budget seconds:", MAX_AUDIT_RUN_SECONDS)

if planned_audit_days:

    print("First planned day:", planned_audit_days[0])
    print("Last planned day:", planned_audit_days[-1])

AUDIT_PLAN_PASSED = True

print("Audit execution plan: PASS")


# ------------------------------------------------------------
# 10. Audit one day
# ------------------------------------------------------------

def execute_daily_integrity_audit(day, executor):

    assert AUTHORIZE_AUDIT_WRITE is True
    assert day not in completed_audit_days

    day_started = time.monotonic()

    rows = audit_rows_by_day[day]

    daily_results = list(
        executor.map(
            audit_one_archive,
            rows
        )
    )

    assert len(daily_results) == ARCHIVES_PER_DAY

    failures = [
        result for result in daily_results
        if result["status"] not in ACCEPTED_STATUSES
    ]

    if failures:

        failure_document = {
            **AUDIT_REFERENCE,
            "report_type": "AUDIT_FAILURE",
            "day": day,
            "created_at_utc": (
                datetime.now(timezone.utc).isoformat()
            ),
            "audited_archives": len(daily_results),
            "failed_archives": len(failures),
            "failures": failures
        }

        failure_path = AUDIT_ROOT / (
            f"failure_{day}_{uuid.uuid4().hex}.json"
        )

        persist_audit_document(
            failure_path,
            failure_document
        )

        print("\n=== Archive Audit Failure ===")

        for result in failures[:20]:

            print(
                result["interval"],
                result["dataset"],
                result["error"],
                result["invalid_row_examples"]
            )

        print("Failure report:", failure_path)

        raise RuntimeError(
            f"Audit stopped on {day}. "
            f"Failed archives: {len(failures)}"
        )

    print("Quality issue archives:", sum(not r["quality_ok"] for r in daily_results))
    print("Quality issue rows:", sum(r["quality_issue_rows"] for r in daily_results))
    # All 288 archives passed integrity checks.
    # Construct and validate before writing.

    document = make_daily_checkpoint(
        day,
        daily_results
    )

    validated_records = validate_daily_checkpoint(
        document,
        day
    )

    assert not (
        set(validated_records)
        & set(verified_audit_records)
    )

    path = checkpoint_path(day)

    checkpoint_sha256 = persist_audit_document(
        path,
        document
    )

    # Confirm persisted document before updating memory.

    persisted_document = json.loads(
        path.read_bytes()
    )

    persisted_records = validate_daily_checkpoint(
        persisted_document,
        day
    )

    assert persisted_records == validated_records

    verified_audit_records.update(
        persisted_records
    )

    completed_audit_days.add(day)

    audit_checkpoint_hashes[day] = (
        checkpoint_sha256
    )

    day_elapsed = time.monotonic() - day_started

    return {
        "day": day,
        "archives": len(persisted_records),
        "rows": document["total_rows"],
        "compressed_bytes": document["compressed_bytes"],
        "expanded_bytes": document["expanded_bytes"],
        "elapsed_seconds": day_elapsed,
        "checkpoint_sha256": checkpoint_sha256
    }


# ------------------------------------------------------------
# 11. Bounded full audit execution
# ------------------------------------------------------------

def execute_full_integrity_audit():

    assert AUTHORIZE_AUDIT_WRITE is True
    assert AUDIT_PLAN_PASSED is True

    assert not any([
        AUTHORIZE_DOWNLOAD,
        AUTHORIZE_ARCHIVE_MODIFICATION,
        AUTHORIZE_LEDGER_MODIFICATION,
        AUTHORIZE_BRONZE_INGESTION
    ])

    AUDIT_ROOT.mkdir(
        parents=False,
        exist_ok=True
    )

    execution_started = time.monotonic()

    initial_days = len(completed_audit_days)
    initial_archives = len(verified_audit_records)

    newly_audited_bytes = 0
    newly_audited_rows = 0
    newly_audited_days = 0

    day_durations = []

    run_status = "BATCH_LIMIT"

    print("\n=== Full Integrity Audit Execution ===")

    with ThreadPoolExecutor(
        max_workers=INTEGRITY_AUDIT_WORKERS
    ) as executor:

        for day in planned_audit_days:

            elapsed = (
                time.monotonic() - execution_started
            )

            # Soft budget: finish an in-progress day,
            # but avoid starting another near the limit.

            estimated_next_day = max(
                day_durations[-5:],
                default=120.0
            )

            if (
                elapsed + estimated_next_day
                > MAX_AUDIT_RUN_SECONDS
            ):

                run_status = "TIME_BUDGET_STOP"
                break

            result = execute_daily_integrity_audit(
                day,
                executor
            )

            newly_audited_days += 1

            newly_audited_bytes += (
                result["compressed_bytes"]
            )

            newly_audited_rows += result["rows"]

            day_durations.append(
                result["elapsed_seconds"]
            )

            total_verified = len(
                verified_audit_records
            )

            progress = (
                total_verified
                / EXPECTED_ARCHIVES
                * 100
            )

            print(
                f"[{len(completed_audit_days)}/"
                f"{EXPECTED_DAYS} days] "
                f"{day} | "
                f"Archives: "
                f"{total_verified:,}/"
                f"{EXPECTED_ARCHIVES:,} | "
                f"{progress:.2f}% | "
                f"Day rows: {result['rows']:,} | "
                f"Day seconds: "
                f"{result['elapsed_seconds']:.2f} | "
                f"CHECKPOINT_VERIFIED"
            )

            print(
                "Checkpoint SHA-256:",
                result["checkpoint_sha256"]
            )

    assert len(completed_audit_days) == (
        initial_days + newly_audited_days
    )

    assert len(verified_audit_records) == (
        initial_archives
        + newly_audited_days * ARCHIVES_PER_DAY
    )

    if len(verified_audit_records) == EXPECTED_ARCHIVES:

        run_status = (
            "COMPLETE_PENDING_FINAL_REPORT"
        )

    execution_elapsed = (
        time.monotonic() - execution_started
    )

    print("\n=== Full Integrity Audit Run Summary ===")

    print("Initial verified days:", initial_days)
    print("Newly verified days:", newly_audited_days)

    print(
        "Total verified days:",
        len(completed_audit_days)
    )

    print(
        "Total verified archives:",
        len(verified_audit_records)
    )

    print(
        "Remaining archives:",
        EXPECTED_ARCHIVES
        - len(verified_audit_records)
    )

    print(
        "Newly verified rows:",
        newly_audited_rows
    )

    print(
        "Newly verified compressed GB:",
        newly_audited_bytes / 1e9
    )

    print(
        "Execution elapsed seconds:",
        round(execution_elapsed, 2)
    )

    if execution_elapsed > 0:

        print(
            "Compressed throughput MB/s:",
            round(
                newly_audited_bytes
                / 1e6
                / execution_elapsed,
                3
            )
        )

    print("Run status:", run_status)

    return run_status


# ------------------------------------------------------------
# 12. Execution authorization gate
# ------------------------------------------------------------

AUDIT_RUN_STATUS = "DRY_RUN"

try:

    assert AUDIT_PLAN_PASSED is True

    if not AUTHORIZE_AUDIT_WRITE:

        print("\n=== Dry Run Result ===")
        print("Audit execution authorized: False")
        print("No audit checkpoints created.")
        print("No full archive audit executed.")
        print("No persistent writes performed.")

    elif not planned_audit_days:

        AUDIT_RUN_STATUS = (
            "COMPLETE_PENDING_FINAL_REPORT"
        )

        print("All daily checkpoints already exist.")

    else:

        AUDIT_RUN_STATUS = (
            execute_full_integrity_audit()
        )

except BaseException:

    AUDIT_RUN_STATUS = "STOPPED_REVIEW_REQUIRED"
    raise

finally:

    AUTHORIZE_AUDIT_WRITE = False

    print("\n=== Final Cell 5 Status ===")

    print("Run status:", AUDIT_RUN_STATUS)

    print(
        "Verified archives:",
        len(verified_audit_records)
    )

    print(
        "Completed days:",
        len(completed_audit_days)
    )

    print(
        "Remaining days:",
        EXPECTED_DAYS
        - len(completed_audit_days)
    )

    print("Audit write authorized:", AUTHORIZE_AUDIT_WRITE)
    print("Download authorized:", AUTHORIZE_DOWNLOAD)

    print(
        "Archive modification authorized:",
        AUTHORIZE_ARCHIVE_MODIFICATION
    )

    print(
        "Ledger modification authorized:",
        AUTHORIZE_LEDGER_MODIFICATION
    )

    print(
        "Bronze ingestion authorized:",
        AUTHORIZE_BRONZE_INGESTION
    )

    print("No HTTP requests performed.")
    print("No downloads performed.")
    print("No extracted TSV files saved.")
    print("No raw archive modifications performed.")
    print("No ledger modifications performed.")
    print("No Bronze or Silver tables modified.")

    print(
        "Total cell elapsed seconds:",
        round(time.monotonic() - audit_started, 2)
    )

    print("AUDIT_PLAN_PASSED:", AUDIT_PLAN_PASSED)

    print(
        "FULL_INTEGRITY_AUDIT_PASSED:",
        FULL_INTEGRITY_AUDIT_PASSED
    )


# COMMAND ----------

# Cell 6 — Final Independent Audit Reconciliation (read-only)
import json, hashlib, time
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

FULL_INTEGRITY_AUDIT_PASSED = False
BRONZE_INGESTION_READY = False
started_final = time.monotonic()
assert all([AUDIT_PREFLIGHT_PASSED, LEDGER_AUDIT_PASSED,
            PHYSICAL_AUDIT_PASSED, INTEGRITY_FUNCTIONS_READY, AUDIT_PLAN_PASSED])
assert not any([AUTHORIZE_AUDIT_WRITE, AUTHORIZE_DOWNLOAD,
                AUTHORIZE_ARCHIVE_MODIFICATION, AUTHORIZE_LEDGER_MODIFICATION,
                AUTHORIZE_BRONZE_INGESTION])

# A. Fresh snapshot fingerprints (no archive decompression).
assert file_sha256(MANIFEST_PATH) == EXPECTED_MANIFEST_SHA256
assert file_sha256(BOOTSTRAP_PATH) == EXPECTED_BOOTSTRAP_SHA256
fresh_segments = sorted(LEDGER_ROOT.glob('segment_*.json'))
assert len(fresh_segments) == EXPECTED_INCREMENTAL_SEGMENTS
assert all(p.is_file() and not p.is_symlink() for p in fresh_segments)
with ThreadPoolExecutor(max_workers=4) as pool:
    fresh_segment_hashes = dict(zip(map(str, fresh_segments), pool.map(file_sha256, fresh_segments)))
assert fresh_segment_hashes == segment_fingerprints
fresh_ledger_hash = hashlib.sha256(canonical_json_bytes({
    'bootstrap_sha256': EXPECTED_BOOTSTRAP_SHA256,
    'segments': fresh_segment_hashes})).hexdigest()
assert fresh_ledger_hash == LEDGER_INVENTORY_SHA256 == EXPECTED_LEDGER_INVENTORY_SHA256
print('Manifest and ledger fingerprint recheck: PASS')

# Re-enumerate every physical directory and compare size/mtime snapshot.
for parent, children in [(ARCHIVE_ROOT, expected_year_dirs)] + [
    (parent, {p for p in child_set if str(Path(p).parent) == parent})
    for parent_set, child_set in [(expected_year_dirs, expected_month_dirs),
                                  (expected_month_dirs, expected_day_dirs)]
    for parent in sorted(parent_set)]:
    discovered, issues = inspect_directory_level(parent, children)
    assert not issues and discovered == children, issues[:10]
fresh_physical = {}
with ThreadPoolExecutor(max_workers=4) as pool:
    for result in pool.map(audit_physical_day, daily_assignments):
        assert not result['issues'] and not result['part_files'] and not result['unexpected_files'], result['day_dir']
        assert not (fresh_physical.keys() & result['files'].keys())
        fresh_physical.update(result['files'])
assert fresh_physical == physical_inventory
fresh_physical_hash = hashlib.sha256(canonical_json_bytes(fresh_physical)).hexdigest()
assert fresh_physical_hash == PHYSICAL_INVENTORY_SHA256 == EXPECTED_PHYSICAL_INVENTORY_SHA256
print('Physical inventory recheck: PASS (size/mtime, not a second content hash)')

# B. Independently reread checkpoints; compare to external execution-log hashes.
# The reference dictionary is extracted from the supplied completed execution log
# and first-day inspection, not from the checkpoint files themselves.
REFERENCE_CHECKPOINT_HASHES = {'20260615': 'ef3ae6f416b8f800c81aec42c0e1ed54268889f4eb2b080fd679ea23b36c2ce5',
 '20260616': '3831f85d9f3664d1bc26ff9bc7153970336459b79532dce6836849c12a0880c1',
 '20260617': '80a0a1d4840526ab0d5e928db354c2e96af788abab69c7bed202fd8ba6807588',
 '20260618': 'a2fa9926f5a24ade89acc196089cfb57a2e432512a19d920ca420ba9f6f5bd85',
 '20260619': '0452bb187e90233349dd89b6bb528e1fd15caca03a3ad1086f274c35c4cb47d4',
 '20260620': '1e8bb3433d537fe38472e2387fec6bbc0db1382976b4b6c295861fbc934aa357',
 '20260621': '994159ea79a6f185777d275c74082789112932ffdcbd8d7788a35162f0009c31',
 '20260622': '2f20b75434642a775ab853e2427decda4771a9a78afaea0cf807fed4adc7c387',
 '20260623': '75eb1236edaa401629dc414476275f9f29c10c7a5c22ff954cd7e9565febf100',
 '20260624': 'a723f140433d74f9be5034cfd66add9ed608b63919660ea23839f830233325c7',
 '20260625': '34cd23b04825d131f79f6bd83e0935e0f41fb78cecbd4c759bc0197d488fb5c2',
 '20260626': 'aa0b41cb5ff0b13e98a5ee5483c4ffc3e783173f5d4109e06afe0ba91794e443',
 '20260627': '12286335d558fe6ab0a4409a49809695605e841c571171bc48155267cf8a0e5a',
 '20260628': '3829b81664b1bf9a1d5a1e4ea16fa678262d399c5617c482da488e847e0fed65',
 '20260629': '121ae7063bbc95893d3eb5067247b1f665aa4474ebea360733843c6153672d30',
 '20260630': 'd644b22928cd53a0375044f73ab4f70318ec7381090b90a17e3f74847f4d32a3',
 '20260701': '05a9f51ef75f4982caebcab33dee9e3bb231faad6eb9ecca054fc75667051964',
 '20260702': '2c2f19a01589e04ff392ea13d5b7085c4d3694158bc0ab657dc6d73b45279040',
 '20260703': '8ee58a6ceb8332a72b20b9679fe110843dc151addc99d3ba840b742649f32eb4',
 '20260704': 'e0d21680508aba968765e89bc296bc5f8827472f099915965694e2ab9cb28ba7',
 '20260705': 'cb0ded2daf65e17cd8de45958d64c834850c49b59c6caced449f07d93b72b3dc',
 '20260706': '5c62ca8d67fa7f7648949d6df86e044e1ec266ea75487044bfd25f1f85fbcaa5',
 '20260707': 'ade914222259b4d2fc3010880d5ca18e8b5b5af859ccca5ab1c3d82c4fe8755b',
 '20260708': '698c331a1d9e8fe6a3d00fbb8193115f3e196226461efa2b46b0437bb2cd996c',
 '20260709': '377cd474d3032762d2962d4ea737242355ad239c9712353452483d3b792ca203',
 '20260710': '57ac211d92baf82aa955125c68415e78106aff32f739e9cb02ac7d755505c1af',
 '20260711': 'b5925e343c6c005e8428f965773c3bddf68da161115baffdefb78752803db410',
 '20260712': 'f378542ca37bf97d822bf3b85d1d410a6efb813bb16328d4832095e2242d8ef4',
 '20260713': '0241f523279afceeb3ecf1407207c5dd16f8503bbfe3405db75510ef4642510d',
 '20260714': 'ab30d97767c17f86c147d789407c709cb659b96fd21461d576f6ba8157ea2bbb',
 '20260715': '2ad4d8681d65624b8102a8ec4fdcb5434e397b74245f7d32a5d9a4fce8ec8a26',
 '20260716': '7e858048662f75b059e80ba702136a4d285896f8180434d7498b2424b27a42a4',
 '20260717': '09c2fb7d638f20ce11532140145b8a86cf79f2bc015661a502fd5a927b954402',
 '20260718': 'cd75b63978acb871ee5c1fccf44e8cac80406f4393ee95283ef379da7dbc5220',
 '20260719': '047616e89e9662783e26714ec49c0191dc4b1df6b18a2af1d951bdbcb2a602fd',
 '20260720': '03e09758d79d49d300785b2c0c46c75461249754f2885756676b352b983d55ae',
 '20260721': '18a6f5391ba0b70ef6f84c061d91d24b0d21b7f64df051a10283971fc1f51c57',
 '20260722': 'd6188167dd30efbd0d2fbdfe4ae79c7e5f42f8a2e69e2fd7f33feaf618107e46',
 '20260723': '2c5071f87eed2db85cf8574d97c6ff5ad80a7d2d580a499d58f6b54c039fe318',
 '20260724': 'f84a30aa3e1a697418ca9e7f836fd09a2fccddfd9e44a51c83149c5fdebcbdcf',
 '20260725': '91769af901a9077a6618cbeb7f019b4a18ede353e713fd0863589fa615950cb1',
 '20260726': '7a810ca3206a30218274709c2991308b707de57df1b98a91990f6f23da9c042a',
 '20260727': 'c9fb14ba03c0ccbd76910fa1072a5d05041dda1469571174b54cc0dc53add2a3',
 '20260728': '3e46411f8332224ba64ba40cba3f8eb64086224bca58cdab95c54203087b96ba',
 '20260729': '9a3402b7e62db448934eae41020eddf45276e08cf1b25e5a91988c57040c295a',
 '20260730': '38f2bdb8804f3d43c86d32fc25f43be4190444c210deb532e831d979e4e0d0a1',
 '20260731': 'b3712a349024e6f5644eee6c0dda2f070b2b657ddeb5b127ad4de6b1b49e1331',
 '20260801': '8c5e5aa845836a827dbd404f5e75442b4861e00315591fb3370704e7ce3eaece',
 '20260802': '88940529d28d0471d8649d57865a4654be230fd0cdcc09aa9761d906fc170a35',
 '20260803': '64c32a049fe0b7e7672ae28570ed8b7603634ec45104a3fedfe9cb9e71474a3d',
 '20260804': 'b4429c36c6e8253e2d3eee35dc80583936956b0c9c23632a75e881700eb30b65',
 '20260805': 'be1d5e437ec3d66f8ac68dbc1b952486f233faee56f65d4daf7a25f7435fb3d4',
 '20260806': '94950d0f1c724ac548d4aabe7542dd5605933ace7a77e6788f14aa91b06d379f',
 '20260807': 'fc8c646f2f8e7851409ae1a52b43e3b9761a6033ca5d6edee0809dfa76503beb',
 '20260808': '86913d7b51d45423ff8c75423f81c85bf5207f2179514adf56b3ccce26e0b6a5',
 '20260809': '9730495dd4c96b9e8ef376b522145acbb836a53fe44bd5de8ea4d32721948e04',
 '20260810': '3c73300d99ab11de7f56e55e7fa484721f83499747b164c423e51317c1bcb251',
 '20260811': 'aec01c72de5b343edb9856e04dbb18fbe81d1b60fca6b623267cff31cd26865e',
 '20260812': '5d6a13611323f1f8554151367e1f05e14d9eae73eeec3ca604777a33cbc272cc',
 '20260813': '3ae51f057a8041ad5fd6a24ffd3235c4345606d71c23379bffb75e9561e6018a',
 '20260814': '5544c9e7de365faeb45cddb4abac3f88af746218725d202f59a9a959e3d89d1d',
 '20260815': 'f796b659645d2d87533fba36f6ac3cacfe2eb651dd5c2d42ff690840082aba0a',
 '20260816': 'a997de20f8daee6945d5177661078449f52b271a8c77339662567815b9cc9703',
 '20260817': 'b44c26eeaa195eede079f228807f408ab822e8a3446f9de866ace575ea05d0fb',
 '20260818': 'c7194499a4457b692a9b70126a28962a989642ae7d7c4722af5ecccec20f6d28',
 '20260819': '0ba5df432da3a11c52908511cf0b33286fd1164e4ac0e408f466857d834198da',
 '20260820': 'df0bd43841dcf79c38825cb89fee02d1864749bcc534e9bfb85168e800a27bd3',
 '20260821': 'd112280e02282eec8599b9a4058f7fc45014e14b30a61bba0c84ef963344b61d',
 '20260822': '2b0b52ed0461f54c5310ef71f2061f81f26f5e585f657ca3d1aed30f71463a27',
 '20260823': '0a8e9f48157598a35734dce0b4dd7c6c904a93e98dd7af6e10461f09366560e4',
 '20260824': '63846aabb23cd40c62d1893fc6a2dbd3005a858076d0c3ebf2d05e668681d5a4',
 '20260825': '2bb7ab36d6cdac83e905dd2832566bbcb745a9a2f05f973a255902fcf35d0f19',
 '20260826': 'b516ae3e40e210080992fa3413088288828c8f9e5e805e9cd3ccf54beb4aa7e6',
 '20260827': '6ebcacb57ed5573697e99f85e4b00eb3a2110c65291df956a9c2e28c91b07470',
 '20260828': 'c047d18186e05a7ff7b4ac495d80a786ac895103759a2c9f99d471ad0ebdef2b',
 '20260829': '53c4e0f93da222c9ed7972987383721e59f229c9762800628fa187458d0f4cc8',
 '20260830': 'e4e6d01f5dc2e263fc775f274b6a939e96613325fd9ba640dce1de434abc60c7',
 '20260831': 'b9d5db2323a81b7f7261ae6055440e7cd5754bbe865f85227102f3ecd88bc9e8',
 '20260901': 'cd5f735361e4389183ec6a53b863a5e9f7b88986888229be5cedb3a04ea1b673',
 '20260902': 'f1f90883b1b6e9f468a19dcb04d6a24be299064a65bf250cb6afcd34340407f4',
 '20260903': '467f942b989f357ff9dfbd43ce54c00a37a9da147139bb99a063ea3e14dcb0f8',
 '20260904': 'b8242162b6cc41bc3b06224da59ba4d819e372f64f0efc2fa85ec47b53bd90b8',
 '20260905': 'afb17ebd2db9cfecf16d39f222cde1b2b9f4e2aa8a06fc2ed6c3de1e717ae887',
 '20260906': 'cf9dc8dc6f4eff492a10266cfde00313160239ef63c925c1ab18bb4583f32d73',
 '20260907': '12d586f14021cf345a7789c55c53d484d3352254f419153042a234d9d70fe76c',
 '20260908': '81f3b78a411a4b504b31701a18d49c781b01fe4e70b4270680b6be8b75cd9def',
 '20260909': '09ffc63f430dacdb95c76526e6e5d16d5753463a9411bbf57296e386b12e25bd',
 '20260910': '80ffe4b84bbd17cad8f5bf4887f4351052395fb4f5bc6dc75cff1c9114410a34',
 '20260911': 'fd08d801ab61924b5a459cca03db8186d2e4971e29494ab2c685a97572c70488',
 '20260912': 'dc4f0c92a86b62ae4482dc6e5dd665d72067e10163d5540cddc9a64ad0421537',
 '20260913': 'fa87c2be15605b0521af0f9fc1d27d4beccf5e5bb183cdbe0b5c256afa088554',
 '20260914': '9d6f2b66cf7b974322e647e9246d1089feef06677fdf7b966d649f9a6484e652',
 '20260915': 'cd7a2dca2f507f99b04e27d488c2b6c424e7f6f9691b673885addb6c466a3377',
 '20260916': 'df14fca5cdfd714d03ace5bc737bfbf123fd6fa195e4703b3968e0094cb11054',
 '20260917': 'edd48fb92f8be70da54e9e918ee4a589e8b20f66198cf3c3c0f62797878c51e9',
 '20260918': '4051e3a1ce6bf5182dba9eeed43406b4dabad1d13e280e01a34f0c3bd22feb79',
 '20260919': 'eda9149148f38f7e005acd3b8c32a9d7d5da3f5b557c0890530ff1c3d1c8f28c',
 '20260920': '3c2f791b0874b4e30c5f3e703f722f32d809454f06a5894ebb6c695f64de7492',
 '20260921': 'c4c6275a30d580698afbeee2e7fa79c6d85c4168e3a3ccf338233ec691a80637',
 '20260922': 'a3f62c10bcb51d14a6f943dee7dba62d0e119a79376e692e7f2a9c67934cc12d',
 '20260923': '8b1271254992f5613324bfb4a78f038bef5d9a73577dace5b5382fe4c630b32b',
 '20260924': 'd6b8b46d5b893ec60c32f9c0f1c19aec46aa5affbee19f64a170d59ade325c92',
 '20260925': '19f954d59243443192f24e723a4b023398c488c7e8b76f00cb8c6e1e1f43ee07',
 '20260926': 'af9096a49eb8983ddd85b74a76a386aebc8fae5cde6817617c672e536fa54bf9',
 '20260927': '171aefb252595d4ce3916e9f3b3cb6f27832e0aa81fa3b988e774cf512b628d5',
 '20260928': 'efaf082e2f442c182c26ae1e18b0e64152024dee79780acf3b91f9bffb50d73c',
 '20260929': '8335a9aacc8dc3105a67c9a97e9f8801c1e737f70da4688ced20b0b703379202',
 '20260930': '8854dfc829b3f9b9e9265904292ca32493f8578ac45ab47703b65d4059cd938d',
 '20261001': 'a9b5749e85d21e033ba575d15095b25379d154621da04ae6e3eaece7234669d5',
 '20261002': '339de063fdd5692c655326d436aabfafd5361217a4ab3f96e9f2601cc937fcea',
 '20261003': '50c51005e6d97b6ece464405404f133f648327d6a5a99a2e1aa5407b0a7e564f',
 '20261004': 'e7ea6f8e9f1293775c8018864e745e2c09b25f0d3c744c5296688382274658c1',
 '20261005': 'dcb4eea28aa6e3893444d6a9a9a194342d226a557c4e18a5a9b73187e3ecc94d',
 '20261006': '6c201aa377588ba1a0e330a3dd6864828d4029c58aa62a78067b4c3a0393ad9f',
 '20261007': '77603396fa427074653f5d2c76473f0aca645ce6977eb4c8870e0c1e07367109',
 '20261008': '1e6b7dd195425de816e69ac5a131c0d77e71f53f7d1604f1a4723ff8f6a0dd85',
 '20261009': '47aeccb54a0c9b18e8bab6eced15dc0ce071a68d54a24e61fd7115f63c9f486e',
 '20261010': '2671dd8ec2fda39aaca1893a8ae9452bdbd2d3c920b5a4936c4a8691848b90e1',
 '20261011': '4e0b39cb8a693527ad85a53fd5b90a6c7e7aa77db5ae3e1571d81afc43be7ad5',
 '20261012': '6cf2bdbc9854df0a78eac1f07616f195187d4f291331c260a2b2b217b6a02057',
 '20261013': '18295bce02266477334c3933cf7e94f9f99b503c74fdc3e7d0bbdf36a154f34a',
 '20261014': '97d3c3f0cb342b846fbfd55835a53fbf31f003fd5b2039032f7822ffea371a2e',
 '20261015': '302598bdd83b8353e36926c3b2e5070d379b4ab46b4c5890f0307193cff1816f',
 '20261016': 'fd1b58d05c76e8419736e675283b758af467a9cf54a11651d93653f0ec0fd08c',
 '20261017': '40b22753d910c6127f6d530824f8f2c675eb80796cb333f38e6913cb8542360c',
 '20261018': '070ea8800412956fc382fd7271f150080b3aecc0b42018e671e461ab06c7b391',
 '20261019': '4887af0f595d7402cf69ae4880a3d52fbc604da7ad9461307608630a4ac9ed54',
 '20261020': 'ffc80c3ca0838aef82f2637197a8036b3e38640d20faf4f159d19207cd6fdec9',
 '20261021': '3612b1f5019cb6300673e991d518c35ada3bcfb8bd50b668e97b6362e0000715',
 '20261022': '851c3c96434f54b6b0ca43bb2e93464b6ef0dff0720f37197c088f16a8b3404d',
 '20261023': '1cee8e98efc603344d1ef5b2a3495776d6c5009d055f3c8b099122109a1d9262',
 '20261024': '38e9aad354a352102e6ba6f2a3e129db5ae3bd45f3448f72a2591199a72a2dfb',
 '20261025': '9b68b528c806f718ddcd809f836a8e3e4f4440e1255bb15c9d207ccb49bdc3f9',
 '20261026': '5b488c61a3ccf73dc66c50e34e0b8ff6d9d129c6965df7cc1c244d467ec65d23',
 '20261027': '7789a50e75ecb0e0631fec2a34e23b539d035c0b11fbd3fbef065461d9fdaa9f',
 '20261028': 'dc0484d59b1fa28445f7a476f1bcee64fa469e195a63433e67ff5f2d0d9277f4',
 '20261029': '9be629067d0097914ec86a291335a9d7306e5d9d895052acfb5cbc10ec297bca',
 '20261030': '99fe2c98abff4c4d118671150ce46725ea76a3b8d22f639d1b50915d578e8475',
 '20261031': '05a074b9669fd93858c5062c5c2deed2d09983a755995fffff53da25a2365775',
 '20261101': '5fabca522bd79bba5784a9adc361ed857b2ed6ab5e13544563038ed17179ed98',
 '20261102': '81f47ae5f1d5cbd99899942ddb478d1970ce98dcf3e51800cef38591ec1c3f3c',
 '20261103': 'ddd27d679ee621e70c5d41f854e9e264dac83ba109a81cfee9b5ec94188a1778',
 '20261104': '8ddb0680e7386a44e5ec2b27613d891c8c801ebfb7054731e6a7a05df7d7ee99',
 '20261105': '3db14ddda713df4bf0768237c8b8574ee22100ac5743102e1905ee8c9cfa5aee',
 '20261106': '303a19b90bf35755a7f4c9a8fadd70afd9f4a5a97eeae64ee5cd87a181611235',
 '20261107': '64ea54e7e57e924a244e6c84d4be0d1cd3f83d06b9aa6d31c387c25112cf21aa',
 '20261108': 'ebfb88dfa747a825e3966580b1d707bcb39297c2b4ee958a7c4048c8771f5401',
 '20261109': '56359d8cf43828278899c43ffb665999c65874e63741831a0e607ac1c20d179f',
 '20261110': 'b9002c50a32c7e03ae180d524da4efb1032ed22125a1b781083d237c5313d731',
 '20261111': '59ae9488e377a674e8b4604d5fbec35d738f56d404c6db6ce3bb6781aef38315',
 '20261112': 'aab0fc0e956de3516dd2d46536007267a6b9d59ef1a678fa9628834ced1db48d',
 '20261113': '354e15d0a2f933dd2140fe52c362b20adf216b2a6e7f1dbece0c9ff988b5b970',
 '20261114': 'f2ffdc71c13de97b149dd951d1ed2be49a36b29ea6660e9e3088b8f461422aa1'}
assert set(REFERENCE_CHECKPOINT_HASHES) == set(all_audit_days)
assert len(REFERENCE_CHECKPOINT_HASHES) == EXPECTED_DAYS
assert AUDIT_ROOT.is_dir() and not AUDIT_ROOT.is_symlink()
paths = sorted(AUDIT_ROOT.iterdir())
assert all(p.is_file() and not p.is_symlink() for p in paths)
assert {p.name for p in paths} == {f'day_{d}.json' for d in all_audit_days}
final_records = {}
final_checkpoint_hashes = {}
for path in paths:
    day = path.name[4:-5]
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    assert digest == REFERENCE_CHECKPOINT_HASHES[day], day
    document = json.loads(payload)
    records = validate_daily_checkpoint(document, day)
    assert not (final_records.keys() & records.keys()), day
    final_records.update(records)
    final_checkpoint_hashes[day] = digest
assert set(final_records) == set(manifest_by_key) == set(audited_ledger) == expected_keys
assert len(final_records) == EXPECTED_ARCHIVES
assert {r['archive_path'] for r in final_records.values()} == set(fresh_physical)
assert len({r['interval'] for r in final_records.values()}) == EXPECTED_INTERVALS
assert len({r['interval'][:8] for r in final_records.values()}) == EXPECTED_DAYS
print('Checkpoint digest / identity / coverage reconciliation: PASS')

# C. Aggregate actual checkpoint records, not estimates.
metrics = ['row_count','quality_issue_rows','invalid_utf8_rows','invalid_column_rows',
           'blank_rows','actual_bytes','actual_expanded_bytes']
final_df = pd.DataFrame([{k:r[k] for k in ['interval','dataset','status'] + metrics}
                         for r in final_records.values()])
final_df['has_quality_issue'] = final_df.status.eq('VERIFIED_WITH_QUALITY_ISSUES')
final_df['month'] = final_df.interval.str[:6]
agg = {k:(k,'sum') for k in metrics}
agg.update(archives=('interval','size'), quality_issue_archives=('has_quality_issue','sum'))
final_dataset_summary = final_df.groupby('dataset').agg(**agg).reset_index()
final_month_summary = final_df.groupby('month').agg(**agg).reset_index()
final_status_counts = Counter(final_df.status)
totals = {k:int(final_df[k].sum()) for k in metrics}
assert totals['row_count'] == 70824589
assert totals['actual_bytes'] == EXPECTED_TOTAL_BYTES
assert totals['actual_expanded_bytes'] == 211930904924
assert final_status_counts == {'VERIFIED':43829,'VERIFIED_WITH_QUALITY_ISSUES':235}
assert totals['quality_issue_rows'] == 246
for dataset in DATASETS:
    subset = final_df[final_df.dataset == dataset]
    assert len(subset) == EXPECTED_INTERVALS
    assert int(subset.actual_bytes.sum()) == EXPECTED_DATASET_BYTES[dataset]
print('\n=== Dataset Summary ==='); display(final_dataset_summary)
print('\n=== Monthly Summary ==='); display(final_month_summary)

# D. Row-level quality inventory, with overlap-safe row counts.
quality_rows = []
quality_fields = []
for key, record in final_records.items():
    for detail in record['quality_details']:
        identity = dict(interval=key[0], dataset=key[1], archive_path=record['archive_path'],
                        archive_sha256=record['archive_sha256'], line_number=detail['line_number'],
                        row_sha256=detail['row_sha256'])
        quality_rows.append({**identity, **{k:detail[k] for k in
            ['actual_columns','invalid_column','blank','invalid_utf8']}})
        for error in detail['utf8_errors']:
            expected_name = (GKG_COLUMNS[error['column_number']-1]
                if key[1]=='gkg' and not detail['invalid_column'] else f"column_{error['column_number']}")
            assert error['column_name'] == expected_name
            quality_fields.append({**identity, **error})
final_quality_rows = pd.DataFrame(quality_rows)
final_quality_fields = pd.DataFrame(quality_fields)
assert len(final_quality_rows) == totals['quality_issue_rows']
assert not final_quality_rows.duplicated(['interval','dataset','line_number']).any()
for flag, metric in [('invalid_utf8','invalid_utf8_rows'),('invalid_column','invalid_column_rows'),('blank','blank_rows')]:
    assert int(final_quality_rows[flag].sum()) == totals[metric]
print('\n=== Quality Row Inventory ==='); display(final_quality_rows)
print('\n=== Affected Fields (one recorded decode error per affected field) ===')
if not final_quality_fields.empty:
    display(final_quality_fields.groupby(['dataset','column_number','column_name','invalid_bytes_hex','error_reason']).size().reset_index(name='affected_fields'))
    display(final_quality_fields)
else:
    print('No UTF-8 field errors')

# E. Final gate. No Bronze authorization; quality policy is a separate decision.
assert file_sha256(MANIFEST_PATH) == EXPECTED_MANIFEST_SHA256
assert file_sha256(BOOTSTRAP_PATH) == EXPECTED_BOOTSTRAP_SHA256
assert {p.name for p in AUDIT_ROOT.iterdir()} == {p.name for p in paths}
assert not any([AUTHORIZE_AUDIT_WRITE, AUTHORIZE_DOWNLOAD, AUTHORIZE_ARCHIVE_MODIFICATION,
                AUTHORIZE_LEDGER_MODIFICATION, AUTHORIZE_BRONZE_INGESTION])
FINAL_CHECKPOINT_INVENTORY_SHA256 = hashlib.sha256(canonical_json_bytes(final_checkpoint_hashes)).hexdigest()
print('\n=== Final Independent Audit Report ===')
print('Daily checkpoints:', len(final_checkpoint_hashes))
print('Verified archives:', len(final_records))
print('Status counts:', dict(final_status_counts))
print('Totals:', totals)
print('Rows without detected quality issues:', totals['row_count']-totals['quality_issue_rows'])
print('Checkpoint inventory SHA-256:', FINAL_CHECKPOINT_INVENTORY_SHA256)
print('No persistent writes, network requests, or archive decompression performed.')
print('Elapsed seconds:', round(time.monotonic()-started_final,2))
FULL_INTEGRITY_AUDIT_PASSED = True
print('FULL_INTEGRITY_AUDIT_PASSED:', FULL_INTEGRITY_AUDIT_PASSED)
print('BRONZE_INGESTION_READY:', BRONZE_INGESTION_READY)
print('AUTHORIZE_BRONZE_INGESTION:', AUTHORIZE_BRONZE_INGESTION)


# COMMAND ----------


# ============================================================
# Step 6B — First Daily Checkpoint Verification
# Read-only
# ============================================================

from pathlib import Path
from collections import Counter
import json
import hashlib
import pandas as pd

checkpoint_path = Path(
    "/Volumes/workspace/gdelt/gdelt_direct_raw/"
    "final_audit_v1_1/day_20260615.json"
)

assert checkpoint_path.is_file()

payload = checkpoint_path.read_bytes()
document = json.loads(payload)
records = document["records"]

print("=== Checkpoint Identity ===")
print("Path:", checkpoint_path)
print("SHA-256:", hashlib.sha256(payload).hexdigest())
print("Record count:", len(records))

assert len(records) == 288

status_counts = Counter(
    record["status"] for record in records
)

print("\n=== Archive Status Counts ===")

for status, count in sorted(status_counts.items()):
    print(f"{status}: {count}")

df = pd.DataFrame(records)

assert df["integrity_ok"].all()

print("\n=== Dataset Summary ===")

display(
    df.groupby("dataset").agg(
        archives=("interval", "count"),
        total_rows=("row_count", "sum"),
        quality_issue_rows=("quality_issue_rows", "sum"),
        invalid_utf8_rows=("invalid_utf8_rows", "sum"),
        invalid_column_rows=("invalid_column_rows", "sum"),
        blank_rows=("blank_rows", "sum"),
        compressed_bytes=("actual_bytes", "sum"),
        expanded_bytes=("actual_expanded_bytes", "sum")
    ).reset_index()
)

quality_df = df[df["quality_issue_rows"] > 0]

print("\n=== Quality Issue Archives ===")

display(
    quality_df[
        [
            "interval",
            "dataset",
            "status",
            "row_count",
            "integrity_ok",
            "quality_ok",
            "quality_issue_rows",
            "invalid_utf8_rows",
            "invalid_column_rows",
            "affected_columns"
        ]
    ]
)

print("\n=== Clean Archive Column Metadata ===")

print(
    Counter(
        json.dumps(
            record["affected_columns"],
            sort_keys=True
        )
        for record in records
        if record["quality_ok"]
    )
)

print("\n=== Checkpoint Verification Summary ===")

print("Integrity verified archives:", len(records))
print("Total rows:", int(df["row_count"].sum()))
print("Quality issue archives:", len(quality_df))
print("Quality issue rows:", int(df["quality_issue_rows"].sum()))
print("Invalid UTF-8 rows:", int(df["invalid_utf8_rows"].sum()))
print("Invalid column rows:", int(df["invalid_column_rows"].sum()))
print("Blank rows:", int(df["blank_rows"].sum()))

assert int(df["actual_bytes"].sum()) == 482272459

print("\nNo persistent writes performed.")
print("No existing files modified.")
print("CHECKPOINT_INSPECTION_PASSED: True")


# COMMAND ----------


# ============================================================
# Step 6B — Failed Archive Diagnostic
# Read-only inspection
# ============================================================

from pathlib import Path
import json
import pandas as pd

AUDIT_ROOT = Path(
    "/Volumes/workspace/gdelt/gdelt_direct_raw/final_audit_v1"
)

failure_paths = sorted(
    AUDIT_ROOT.glob("failure_20260615_*.json")
)

print("=== Failure Report Inventory ===")
print("Failure reports found:", len(failure_paths))

assert failure_paths, "No failure report found."

for path in failure_paths:

    print("\nFailure report:", path)

    document = json.loads(
        path.read_bytes()
    )

    print("Audit day:", document["day"])
    print("Audited archives:", document["audited_archives"])
    print("Failed archives:", document["failed_archives"])

    failures = document["failures"]

    print("\n=== Complete Failure Details ===")

    for i, result in enumerate(failures, start=1):

        print(f"\n--- Failed Archive {i} ---")

        print(
            json.dumps(
                result,
                indent=2,
                ensure_ascii=True
            )
        )

    failure_df = pd.DataFrame(failures)

    columns = [
        "interval",
        "dataset",
        "status",
        "error",
        "metadata_ok",
        "size_ok",
        "md5_ok",
        "zip_structure_ok",
        "member_name_ok",
        "crc_ok",
        "expanded_size_ok",
        "schema_ok",
        "utf8_ok",
        "row_count",
        "valid_column_rows",
        "invalid_column_rows",
        "invalid_utf8_rows",
        "blank_rows",
        "column_count_distribution",
        "invalid_row_examples"
    ]

    print("\n=== Failed Archive Summary ===")
    display(failure_df[columns])

print("\n=== Safety Confirmation ===")
print("No HTTP requests performed.")
print("No downloads performed.")
print("No persistent writes performed.")
print("No files deleted or modified.")
print("Diagnostic status: COMPLETE")


# COMMAND ----------


# ============================================================
# Step 6B — Targeted UTF-8 Diagnostic
# Read-only / No persistent writes
# ============================================================

import io
import json
import zipfile
import hashlib
from pathlib import Path

import pandas as pd

AUDIT_ROOT = Path(
    "/Volumes/workspace/gdelt/gdelt_direct_raw/final_audit_v1"
)

FAILURE_PATH = AUDIT_ROOT / (
    "failure_20260615_"
    "d08d0a85466b4c6286c88eef41fd4065.json"
)

assert FAILURE_PATH.is_file()

document = json.loads(FAILURE_PATH.read_bytes())

failures = document["failures"]

assert len(failures) == 3

GKG_COLUMNS = [
    "GKGRECORDID",
    "DATE",
    "SourceCollectionIdentifier",
    "SourceCommonName",
    "DocumentIdentifier",
    "Counts",
    "V2Counts",
    "Themes",
    "V2Themes",
    "Locations",
    "V2Locations",
    "Persons",
    "V2Persons",
    "Organizations",
    "V2Organizations",
    "V2Tone",
    "Dates",
    "GCAM",
    "SharingImage",
    "RelatedImages",
    "SocialImageEmbeds",
    "SocialVideoEmbeds",
    "Quotations",
    "AllNames",
    "Amounts",
    "TranslationInfo",
    "Extras"
]

assert len(GKG_COLUMNS) == 27

diagnostic_records = []
archive_summaries = []

print("=== Targeted UTF-8 Diagnostic ===")

for failure in failures:

    assert failure["dataset"] == "gkg"

    path = Path(failure["archive_path"])

    assert path.is_file()

    raw = path.read_bytes()

    # Reconfirm identity with the original failure report.

    assert len(raw) == failure["expected_bytes"]

    assert hashlib.md5(raw).hexdigest() == (
        failure["expected_md5"]
    )

    assert hashlib.sha256(raw).hexdigest() == (
        failure["archive_sha256"]
    )

    archive_error_rows = 0
    archive_error_fields = 0
    total_rows = 0

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:

        members = zf.infolist()

        assert len(members) == 1
        assert members[0].filename == (
            failure["archive_member"]
        )

        with zf.open(members[0], "r") as stream:

            for line_number, line in enumerate(
                stream, start=1
            ):

                total_rows += 1

                content = line

                if content.endswith(b"\n"):
                    content = content[:-1]

                    if content.endswith(b"\r"):
                        content = content[:-1]

                try:

                    content.decode(
                        "utf-8",
                        errors="strict"
                    )

                    continue

                except UnicodeDecodeError:

                    archive_error_rows += 1

                fields = content.split(b"\t")

                assert len(fields) == 27

                row_error_fields = 0

                for column_index, field in enumerate(
                    fields
                ):

                    try:

                        field.decode(
                            "utf-8",
                            errors="strict"
                        )

                    except UnicodeDecodeError as exc:

                        row_error_fields += 1
                        archive_error_fields += 1

                        diagnostic_records.append({
                            "interval": failure["interval"],
                            "dataset": failure["dataset"],
                            "line_number": line_number,
                            "column_number": column_index + 1,
                            "column_name": GKG_COLUMNS[
                                column_index
                            ],
                            "field_bytes": len(field),
                            "error_start": exc.start,
                            "error_end": exc.end,
                            "error_reason": exc.reason,
                            "invalid_bytes_hex": (
                                field[
                                    exc.start:exc.end
                                ].hex(" ")
                            ),
                            "row_column_count": len(fields),
                            "row_sha256": (
                                hashlib.sha256(
                                    content
                                ).hexdigest()
                            ),
                            "archive_sha256": (
                                failure["archive_sha256"]
                            )
                        })

                assert row_error_fields > 0

    # Successful EOF consumption also checks ZIP CRC.

    assert total_rows == failure["row_count"]

    assert archive_error_rows == (
        failure["invalid_utf8_rows"]
    )

    archive_summaries.append({
        "interval": failure["interval"],
        "dataset": failure["dataset"],
        "total_rows": total_rows,
        "invalid_utf8_rows": archive_error_rows,
        "invalid_utf8_fields": archive_error_fields,
        "md5_ok": True,
        "sha256_ok": True,
        "crc_ok": True
    })

diagnostic_df = pd.DataFrame(diagnostic_records)
archive_summary_df = pd.DataFrame(archive_summaries)

print("\n=== Archive Diagnostic Summary ===")
display(archive_summary_df)

print("\n=== UTF-8 Error Locations ===")
display(diagnostic_df)

print("\n=== Affected GKG Columns ===")

display(
    diagnostic_df.groupby(
        "column_name"
    ).size().reset_index(
        name="invalid_fields"
    )
)

print("\n=== Final Diagnostic Summary ===")

print("Archives inspected:", len(archive_summaries))

print(
    "Total rows inspected:",
    int(archive_summary_df["total_rows"].sum())
)

print(
    "Invalid UTF-8 rows:",
    int(archive_summary_df["invalid_utf8_rows"].sum())
)

print(
    "Invalid UTF-8 fields:",
    len(diagnostic_records)
)

print("MD5 verification: PASS")
print("Archive SHA-256 verification: PASS")
print("CRC verification: PASS")

print("No HTTP requests performed.")
print("No downloads performed.")
print("No persistent writes performed.")
print("No existing files modified.")
print("No rows removed or replaced.")
print("No Bronze or Silver tables modified.")

print("UTF8_DIAGNOSTIC_COMPLETE: True")
