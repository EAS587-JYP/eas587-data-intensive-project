# Databricks notebook source
# MAGIC %md
# MAGIC # 10_run_backfill — runs the whole pipeline for a date range, month by month
# MAGIC
# MAGIC One click instead of ~20 manual runs. For each month in `start_date`..`end_date` it runs, in order:
# MAGIC `01_bronze` → `02_silver_events` → `03_silver_mentions` → `04_silver_gkg`.
# MAGIC Then once at the end: `05_dq_report` (Jun 15 to `end_date`) → `05b_silver_story_refine` → `06_gold_story_hourly`
# MAGIC → `06b_gold_threads` → `07_gold_story_features`, and with `run_models = true` also `08` and `09`.
# MAGIC If 08 or 09 fail inside the Job (they install packages with %pip), run them by hand afterwards.
# MAGIC
# MAGIC **Safe to re-run.** Months whose Silver is already complete (every day `SUCCESS` for `04_silver_gkg` in
# MAGIC `gdelt_ops.pipeline_runs`) are skipped, and `01_bronze` skips finished days by itself. If the free daily
# MAGIC compute limit stops a run, start it again the next day with the same dates and it continues.
# MAGIC
# MAGIC **Best run as a Job** (it keeps going if your laptop sleeps or the browser closes):
# MAGIC Jobs & Pipelines → Create → Job → task type *Notebook*, path = this notebook, compute *Serverless*,
# MAGIC parameters `start_date`, `end_date`, `run_gold` → Create → **Run now**.

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-29", "Backfill start (inclusive)")
dbutils.widgets.text("end_date", "2026-11-14", "Backfill end (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")
dbutils.widgets.dropdown("run_gold", "true", ["true", "false"], "Run 05-07 at the end")
dbutils.widgets.dropdown("run_models", "false", ["false", "true"], "Also run 08 and 09 after Gold")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import time

RUN_GOLD = dbutils.widgets.get("run_gold") == "true"
TIMEOUT_SECONDS = 4 * 3600          # per notebook call; a month of Bronze takes ~45 min
SILVER_CHAIN = ["./01_bronze", "./02_silver_events", "./03_silver_mentions", "./04_silver_gkg"]
GOLD_CHAIN = ["./05_dq_report", "./05b_silver_story_refine", "./06_gold_story_hourly", "./06b_gold_threads",
              "./07_gold_story_features"]
MODEL_CHAIN = ["./08_model_sustained", "./09_model_forgotten", "./14_secondary_data", "./15_answers_dashboard"]   # 14 after 09: it reads the forgotten list; 09 reads 14's country_context from the previous run
RUN_MODELS = dbutils.widgets.get("run_models") == "true"


def month_chunks(start, end):
    """Split [start, end] into calendar-month pieces (Silver must run in date order, one month at a time)."""
    chunks, cur = [], start
    while cur <= end:
        nxt = (cur.replace(day=28) + _dt.timedelta(days=4)).replace(day=1)
        chunks.append((cur, min(end, nxt - _dt.timedelta(days=1))))
        cur = nxt
    return chunks


def run(nb, start, end):
    t0 = time.monotonic()
    print(f"  -> {nb} {start}..{end}", flush=True)
    dbutils.notebook.run(nb, TIMEOUT_SECONDS, {"start_date": str(start), "end_date": str(end),
                                               "force_rerun": "true" if FORCE_RERUN else "false"})
    print(f"     done in {(time.monotonic() - t0) / 60:.1f} min", flush=True)


chunks = month_chunks(START_DATE, END_DATE)
print(f"Backfill {START_DATE}..{END_DATE}: {len(chunks)} month chunk(s): {[(str(a), str(b)) for a, b in chunks]}")

# COMMAND ----------

# ---------------------------------------------------------------
# Month by month: Bronze -> Silver (skips months whose Silver is already complete)
# ---------------------------------------------------------------
t_all = time.monotonic()
for start, end in chunks:
    days = set(days_in_range(start, end))
    if not FORCE_RERUN and days <= completed_days("04_silver_gkg", "gkg"):
        print(f"{start}..{end}: Silver already complete, skipping")
        continue
    print(f"{start}..{end}:")
    for nb in SILVER_CHAIN:
        run(nb, start, end)     # an error stops the whole backfill; re-run later to continue

print(f"Bronze + Silver finished in {(time.monotonic() - t_all) / 60:.1f} min")

# COMMAND ----------

# ---------------------------------------------------------------
# Once at the end: data-quality report for all loaded days (from Jun 15), then Gold
# ---------------------------------------------------------------
if RUN_GOLD:
    print("Gold and models:")
    for nb in GOLD_CHAIN:
        run(nb, COVERAGE_START, END_DATE)
    if RUN_MODELS:
        for nb in MODEL_CHAIN:
            run(nb, COVERAGE_START, END_DATE)
    display(spark.sql(f"""
        SELECT notebook, MIN(day) AS first_day, MAX(day) AS last_day, COUNT(DISTINCT day) AS days,
               COLLECT_SET(status) AS statuses
        FROM {OPS}.pipeline_runs WHERE day IS NOT NULL GROUP BY notebook ORDER BY notebook"""))
print(f"All done in {(time.monotonic() - t_all) / 60:.1f} min." + ("" if RUN_MODELS else " Next: run 08_model_sustained and 09_model_forgotten."))
