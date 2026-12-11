# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 16_export_findings — one JSON file with every number the public findings page shows
# MAGIC
# MAGIC The Databricks dashboard cannot be shared publicly on Free Edition, so the GitHub Pages site
# MAGIC (`docs/index.html` in the repo) is a static snapshot built from this export. It contains only small summary
# MAGIC tables (no raw GDELT rows): the `dash_*` tables from `15_answers_dashboard`, model fold metrics, SHAP, hazard
# MAGIC ratios, country-context tables and the data-quality rules.
# MAGIC
# MAGIC **Run after 15.** Then download the file: Catalog → workspace → gdelt_ops → Volumes → secondary →
# MAGIC `findings_export.json` → ⋮ → Download.

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-11-14", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")
dbutils.widgets.text("out_path", "/Volumes/workspace/gdelt_ops/secondary/findings_export.json", "Output file")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import datetime as dt
import decimal
import json
import math

OUT = dbutils.widgets.get("out_path")
TABLES = [f"{GOLD}.{t}" for t in [
    "dash_pipeline_counts", "dash_daily_volume", "dash_story_purity", "dash_lifespan",
    "dash_q1_tone_story", "dash_q1_tone_thread", "dash_q2_domains", "dash_q2_syndication", "dash_q3_themes",
    "dash_q4_theme_threads", "dash_avg_curve", "dash_q57_us", "dash_q7_gap", "dash_q6_actors", "dash_q8_triggers",
    "dash_model_a_summary", "dash_model_a_folds", "dash_model_a_shap",
    "dash_model_b_folds", "dash_model_b_hr", "dash_forgotten_top",
    "forgotten_by_context", "comeback_by_context", "context_correlations"]] + [f"{OPS}.v_dq_latest"]


def clean(v):
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    if isinstance(v, decimal.Decimal):
        v = float(v)
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


export = {"generated_at": _utcnow().isoformat(), "coverage": [str(COVERAGE_START), str(COVERAGE_END)], "tables": {}}
for t in TABLES:
    if not spark.catalog.tableExists(t):
        print(f"skip (missing): {t}")
        continue
    df = spark.table(t)
    if t.endswith("v_dq_latest"):
        df = df.select("notebook", "dataset", "rule_id", "description", "rows_in", "rows_affected", "pct_affected", "action")
    rows = [{k: clean(v) for k, v in r.asDict().items()} for r in df.limit(5000).collect()]
    export["tables"][t.split(".")[-1]] = rows
    print(f"{t}: {len(rows)} rows")

with open(OUT, "w") as f:
    json.dump(export, f, ensure_ascii=False)
print(f"Wrote {OUT}")