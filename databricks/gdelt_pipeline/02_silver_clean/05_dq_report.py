# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 05_dq_report — data-quality summary for the report
# MAGIC
# MAGIC Read-only. Summarises `gdelt_ops.dq_results` (latest result per rule), row counts per layer, and the
# MAGIC Events↔Mentions↔GKG linkage rates. The numbers printed here are the ones to quote in the final report.
# MAGIC Creates the view `gdelt_ops.v_dq_latest` (used by the dashboard's data-quality page).

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-06-28", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import functions as F

spark.sql(f"""
CREATE OR REPLACE VIEW {OPS}.v_dq_latest AS
SELECT notebook, dataset, rule_id, description, start_date, end_date, rows_in, rows_affected,
       ROUND(100 * rows_affected / NULLIF(rows_in, 0), 3) AS pct_affected, action, recorded_at
FROM (
  SELECT *, row_number() OVER (PARTITION BY notebook, dataset, rule_id, start_date, end_date
                               ORDER BY recorded_at DESC) AS rn
  FROM {OPS}.dq_results
) WHERE rn = 1
""")

# COMMAND ----------

# MAGIC %md ## 1. Rule results for this date range

# COMMAND ----------

display(spark.table(f"{OPS}.v_dq_latest")
        .where((F.col("start_date") == START_DATE) & (F.col("end_date") == END_DATE))
        .orderBy("notebook", "rule_id"))

# COMMAND ----------

# MAGIC %md ## 2. Rows per layer per day

# COMMAND ----------

def per_day(table, label, valid_only=False):
    df = spark.table(table).where(F.col("_ingest_date").between(START_DATE, END_DATE))
    if valid_only:
        df = df.where("_is_valid")
    return df.groupBy("_ingest_date").agg(F.count("*").alias(label))

layers = [(f"{BRONZE}.events", "bronze_events", True), (f"{SILVER}.events", "silver_events", False),
          (f"{BRONZE}.mentions", "bronze_mentions", True), (f"{SILVER}.mentions", "silver_event_articles", False),
          (f"{BRONZE}.gkg", "bronze_gkg", True), (f"{SILVER}.gkg_docs", "silver_gkg_docs", False)]
result = None
for table, label, valid in layers:
    if spark.catalog.tableExists(table):
        d = per_day(table, label, valid)
        result = d if result is None else result.join(d, "_ingest_date", "full")
display(result.orderBy("_ingest_date"))

# COMMAND ----------

# MAGIC %md ## 3. Linkage and story statistics

# COMMAND ----------

wf = F.col("_ingest_date").between(START_DATE, END_DATE)
m = spark.table(f"{SILVER}.mentions").where(wf)
g = spark.table(f"{SILVER}.gkg_docs").where(wf).select("url_norm").distinct()
ev = spark.table(f"{SILVER}.events").where(wf)

m_stats = m.agg(F.count("*").alias("rows"),
                F.avg((~F.col("left_censored")).cast("double")).alias("linked_to_events"),
                F.countDistinct("url_norm").alias("articles")).first()
gkg_cover = m.select("url_norm").distinct().join(g, "url_norm", "left_semi").count() / max(m_stats.articles, 1)
ev_stats = ev.agg(F.count("*").alias("events"), F.countDistinct("story_id").alias("stories")).first()

summary = [
    ("Events in window", f"{ev_stats.events:,}"),
    ("Stories (after clustering)", f"{ev_stats.stories:,}"),
    ("Events per story", f"{ev_stats.events / max(ev_stats.stories, 1):.2f}"),
    ("Event-article rows", f"{m_stats.rows:,}"),
    ("Mentions linked to a Silver event", f"{100 * m_stats.linked_to_events:.2f}%"),
    ("Distinct mentioned articles", f"{m_stats.articles:,}"),
    ("Mentioned articles with a GKG record", f"{100 * gkg_cover:.2f}%"),
]
display(spark.createDataFrame(summary, "metric string, value string"))