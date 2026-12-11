# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 01_bronze — raw ZIPs → Bronze Delta tables
# MAGIC
# MAGIC Reads the verified GDELT ZIP archives for `start_date`..`end_date` straight from the Volume and writes
# MAGIC `gdelt_bronze.events`, `gdelt_bronze.mentions` and `gdelt_bronze.gkg`.
# MAGIC
# MAGIC **How it works**
# MAGIC - Spark's `binaryFile` source loads each ZIP as one row; `mapInPandas` unzips and splits it on the executors
# MAGIC   (parallel, nothing unzipped is written to disk).
# MAGIC - Days are processed `BATCH_DAYS` (7) at a time per dataset. Each batch is one Delta write using
# MAGIC   `replaceWhere` on `_ingest_date`, so re-running a day **replaces** it and never duplicates it.
# MAGIC - Every day is logged in `gdelt_ops.pipeline_runs`. Days already `SUCCESS`/`CHECK` are skipped, so after a
# MAGIC   quota stop you simply run the notebook again.
# MAGIC - All values stay as raw strings (typing happens in Silver). GKG keeps 12 of 27 columns (decision D3).
# MAGIC
# MAGIC **Rules applied here:** B1 column-count check (bad rows kept with `_is_valid = false` and the raw line),
# MAGIC B2 UTF-8 repair flag, B3 provenance columns, B4 idempotent day overwrite.
# MAGIC Row counts are reconciled with the notebook 03 audit checkpoints (`final_audit_v1_1/day_*.json`).

# COMMAND ----------

# Parameters (shown in the {} Parameters panel). Set these, then Run all.
dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-06-28", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import json
import time
import datetime as dt
from pyspark.sql import functions as F
from pyspark.sql import types as T

NOTEBOOK = "01_bronze"

# Smaller Arrow batches keep executor memory low (each input row is a whole ZIP).
for key, value in {"spark.sql.execution.arrow.maxRecordsPerBatch": "8",
                   "spark.sql.files.maxPartitionBytes": str(64 * 1024 * 1024)}.items():
    try:
        spark.conf.set(key, value)
    except Exception as exc:  # serverless only allows some configs; defaults are fine too
        print(f"(config {key} not settable here: {type(exc).__name__})")

# COMMAND ----------

# ---------------------------------------------------------------
# Parser: one ZIP (bytes) -> rows of raw string fields + provenance.
# Defined here (not in a module) so Spark ships it to the executors by value.
# ---------------------------------------------------------------
PROV_FIELDS = ["_source_file", "_interval_id", "_line_no", "_n_fields",
               "_utf8_repaired", "_is_valid", "_raw_line"]


def make_parser(raw_columns, keep_columns):
    n_expected = len(raw_columns)
    keep_idx = [raw_columns.index(c) for c in keep_columns]

    def parse_zip(path, content):
        """Return a list of output rows (tuples) for one archive."""
        import io
        import zipfile

        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            members = [m for m in zf.namelist() if not m.endswith("/")]
            data = zf.read(members[0])

        interval = path.rsplit("/", 1)[-1].split(".", 1)[0]
        try:                                   # fast path: whole file is valid UTF-8
            lines = data.decode("utf-8").split("\n")
            repaired = None
        except UnicodeDecodeError:             # slow path: decode line by line, flag repairs
            lines, repaired = [], []
            for raw in data.split(b"\n"):
                try:
                    lines.append(raw.decode("utf-8")); repaired.append(False)
                except UnicodeDecodeError:
                    lines.append(raw.decode("utf-8", errors="replace")); repaired.append(True)

        if lines and lines[-1] == "":         # trailing newline at end of file
            lines.pop()
            if repaired:
                repaired.pop()

        out = []
        for i, line in enumerate(lines):
            if line.endswith("\r"):
                line = line[:-1]
            fields = line.split("\t")
            fixed = bool(repaired[i]) if repaired else False
            if len(fields) == n_expected:
                values = [fields[j] if fields[j] != "" else None for j in keep_idx]
                out.append(values + [path, interval, i + 1, len(fields), fixed, True, None])
            else:                               # B1: wrong column count (incl. blank lines)
                out.append([None] * len(keep_idx)
                           + [path, interval, i + 1, len(fields), fixed, False, line[:20000]])
        return out

    def parse_batches(batches):
        import pandas as pd
        cols = list(keep_columns) + PROV_FIELDS
        for pdf in batches:
            for path, content in zip(pdf["path"], pdf["content"]):
                rows = parse_zip(path, bytes(content))
                yield pd.DataFrame(rows, columns=cols)

    return parse_zip, parse_batches


def output_schema(keep_columns):
    return T.StructType(
        [T.StructField(c, T.StringType()) for c in keep_columns]
        + [T.StructField("_source_file", T.StringType()),
           T.StructField("_interval_id", T.StringType()),
           T.StructField("_line_no", T.LongType()),
           T.StructField("_n_fields", T.LongType()),
           T.StructField("_utf8_repaired", T.BooleanType()),
           T.StructField("_is_valid", T.BooleanType()),
           T.StructField("_raw_line", T.StringType())])

# COMMAND ----------

# ---------------------------------------------------------------
# Expected row counts from the notebook 03 audit checkpoints.
# ---------------------------------------------------------------
def expected_rows(day):
    """{dataset: rows} for one day from final_audit_v1_1/day_YYYYMMDD.json, or {} if unreadable."""
    path = f"{AUDIT_CHECKPOINT_ROOT}/day_{day:%Y%m%d}.json"
    try:
        with open(path) as fh:
            records = json.load(fh)["records"]
    except Exception as exc:
        print(f"  (no audit checkpoint for {day}: {type(exc).__name__})")
        return {}
    totals = {}
    for r in records:
        totals[r.get("dataset")] = totals.get(r.get("dataset"), 0) + int(r.get("row_count", 0))
    return totals

# COMMAND ----------

# ---------------------------------------------------------------
# Ingest one batch of days for one dataset.
# ---------------------------------------------------------------
def ingest_batch(dataset, days):
    table = f"{BRONZE}.{dataset}"
    keep = BRONZE_KEEP[dataset]
    _, parse_batches = make_parser(RAW_COLUMNS[dataset], keep)
    globs = [f"{ARCHIVE_ROOT}/{d:%Y/%m/%d}/*/*{SUFFIXES[dataset]}" for d in days]

    raw = spark.read.format("binaryFile").load(globs).select("path", "content")
    parsed = (raw.mapInPandas(parse_batches, schema=output_schema(keep))
                 .withColumn("_ingest_date", F.to_date(F.substring("_interval_id", 1, 8), "yyyyMMdd"))
                 .withColumn("_ingest_run_id", F.lit(RUN_ID))
                 .withColumn("_ingested_at", F.current_timestamp()))

    writer = parsed.write.format("delta").partitionBy("_ingest_date")
    if spark.catalog.tableExists(table):
        day_list = ", ".join(f"DATE'{d}'" for d in days)
        writer.mode("overwrite").option("replaceWhere", f"_ingest_date IN ({day_list})").saveAsTable(table)
    else:
        writer.mode("overwrite").saveAsTable(table)

    # Per-day counts straight from what was written.
    counts = (spark.table(table)
                .where(F.col("_ingest_date").isin(days))
                .groupBy("_ingest_date")
                .agg(F.count("*").alias("rows"),
                     F.sum(F.when(~F.col("_is_valid"), 1).otherwise(0)).alias("invalid"),
                     F.sum(F.when(F.col("_utf8_repaired"), 1).otherwise(0)).alias("utf8"),
                     F.countDistinct("_interval_id").alias("intervals"))
                .collect())
    return {r["_ingest_date"]: r.asDict() for r in counts}

# COMMAND ----------

# ---------------------------------------------------------------
# Main loop: dataset by dataset, BATCH_DAYS at a time, skipping finished days.
# ---------------------------------------------------------------
summary = []
for dataset in DATASETS:
    done = set() if FORCE_RERUN else completed_days(NOTEBOOK, dataset)
    pending = [d for d in days_in_range() if d not in done]
    print(f"\n=== {dataset}: {len(pending)} day(s) to ingest, {len(done & set(days_in_range()))} already done ===")

    for b in range(0, len(pending), BATCH_DAYS):
        batch = pending[b:b + BATCH_DAYS]
        started = dt.datetime.utcnow()
        t0 = time.monotonic()
        try:
            stats = ingest_batch(dataset, batch)
        except Exception as exc:
            log_runs([{"notebook": NOTEBOOK, "dataset": dataset, "day": d, "status": "FAILED",
                       "started_at": started, "message": f"{type(exc).__name__}: {str(exc)[:500]}"}
                      for d in batch])
            raise

        log_rows = []
        for d in batch:
            s = stats.get(d, {"rows": 0, "invalid": 0, "utf8": 0, "intervals": 0})
            exp = expected_rows(d).get(dataset)
            ok = (exp is None or s["rows"] == exp) and s["intervals"] == 96
            status = "SUCCESS" if ok else "CHECK"
            msg = f"intervals={s['intervals']}, utf8_repaired={s['utf8']}"
            if exp is not None and s["rows"] != exp:
                msg += f", audit_expected={exp}, diff={s['rows'] - exp}"
            log_rows.append({"notebook": NOTEBOOK, "dataset": dataset, "day": d, "status": status,
                             "rows_written": s["rows"] - s["invalid"], "rows_quarantined": s["invalid"],
                             "rows_expected": exp, "started_at": started, "message": msg})
            summary.append({"dataset": dataset, "day": str(d), "status": status,
                            "valid_rows": s["rows"] - s["invalid"], "invalid_rows": s["invalid"],
                            "utf8_repaired": s["utf8"], "intervals": s["intervals"], "audit_expected": exp})
        log_runs(log_rows)
        print(f"  {batch[0]}..{batch[-1]}: {sum(r['rows_written'] for r in log_rows):,} rows "
              f"in {time.monotonic() - t0:,.0f}s; statuses={[r['status'] for r in log_rows]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run summary
# MAGIC `CHECK` means the day was written but its row count or interval count differs from the audit — look at the
# MAGIC `message` column in `gdelt_ops.pipeline_runs`. Expect a handful of invalid rows in total (6 over all 5 months)
# MAGIC and ~240 UTF-8 repairs.

# COMMAND ----------

if summary:
    display(spark.createDataFrame(summary))
else:
    print("Nothing to do: every day in range is already ingested (set force_rerun = true to redo).")

# COMMAND ----------

# ---------------------------------------------------------------
# Quarantine view (rule B1) + data-quality records for this run's date range.
# ---------------------------------------------------------------
quarantine_sql = " UNION ALL ".join(
    f"SELECT '{d}' AS dataset, _ingest_date, _source_file, _interval_id, _line_no, _n_fields, _raw_line "
    f"FROM {BRONZE}.{d} WHERE NOT _is_valid"
    for d in DATASETS if spark.catalog.tableExists(f"{BRONZE}.{d}"))
if quarantine_sql:
    spark.sql(f"CREATE OR REPLACE VIEW {BRONZE}.quarantine AS {quarantine_sql}")

for dataset in DATASETS:
    if not spark.catalog.tableExists(f"{BRONZE}.{dataset}"):
        continue
    r = (spark.table(f"{BRONZE}.{dataset}")
           .where(F.col("_ingest_date").between(START_DATE, END_DATE))
           .agg(F.count("*").alias("n"),
                F.sum(F.when(~F.col("_is_valid"), 1).otherwise(0)).alias("bad"),
                F.sum(F.when(F.col("_utf8_repaired"), 1).otherwise(0)).alias("utf8"))
           .first())
    record_dq(NOTEBOOK, dataset, "B1", "Wrong column count (row kept, _is_valid=false)", r.n, r.bad or 0, "quarantine")
    record_dq(NOTEBOOK, dataset, "B2", "Invalid UTF-8 replaced with U+FFFD", r.n, r.utf8 or 0, "flag")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quick look (cheap: one day, 5 rows each)

# COMMAND ----------

for dataset in DATASETS:
    print(dataset)
    display(spark.table(f"{BRONZE}.{dataset}").where(F.col("_ingest_date") == START_DATE).limit(5))