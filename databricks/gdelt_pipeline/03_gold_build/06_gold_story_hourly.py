# Databricks notebook source
# MAGIC %md
# MAGIC # 06_gold_story_hourly — attention curves, fades and comebacks
# MAGIC
# MAGIC Rebuilds three Gold tables from **all** of Silver (no date widgets needed; run after Silver is up to date):
# MAGIC
# MAGIC | Table | Grain | Used for |
# MAGIC | --- | --- | --- |
# MAGIC | `gdelt_gold.story_hourly` | story × hour since start (0–167), only hours with articles | curves, dashboard, Q5/Q7 |
# MAGIC | `gdelt_gold.story_summary` | one row per story | Q1–Q7 descriptives, eligibility, labels |
# MAGIC
# MAGIC **Definitions (00_config, decisions D6–D9)**
# MAGIC - *Story start* `t0` = earliest of first event registration (DATEADDED) and first article.
# MAGIC - *Attention* = distinct articles per hour (from `silver.story_articles`), 7 days (168 h) of follow-up.
# MAGIC - *Excluded*: mentions of events registered before Jun 15 (left-censored) and historical references (E5).
# MAGIC - *Fully observed* = the story has 168 h of data before the end of the loaded data. Only these get labels.
# MAGIC - *Eligible* (ML) = ≥ 10 articles in 7 days and ≥ 3 in the peak hour.
# MAGIC - *Fade* = 3-h smoothed curve below 10% of the running peak for ≥ 12 consecutive hours.
# MAGIC - *Comeback* = after a fade, an hour with smoothed ≥ 25% of the first peak **and** ≥ 3 raw articles.

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-06-28", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import types as T

NOTEBOOK = "06_gold_story_hourly"
ART, EVENTS = f"{SILVER}.story_articles", f"{SILVER}.events"
HOURLY, SUMMARY = f"{GOLD}.story_hourly", f"{GOLD}.story_summary"
CURVE_CFG = dict(fade_frac=FADE_FRACTION, fade_min=FADE_MIN_HOURS, cb_frac=COMEBACK_FRACTION,
                 cb_min=COMEBACK_MIN_ARTICLES, smooth=SMOOTH_HOURS)

# COMMAND ----------

# Curve analysis: analyze_curve() lives in 00_config (shared with topic threads), unit-tested in tests/test_gold_local.py
CURVE_SCHEMA = T.StructType([
    T.StructField("story_id", T.StringType()),
    T.StructField("peak1_smoothed", T.DoubleType()), T.StructField("peak1_raw", T.IntegerType()),
    T.StructField("peak1_hour", T.IntegerType()), T.StructField("faded", T.BooleanType()),
    T.StructField("fade_start_hour", T.IntegerType()), T.StructField("articles_before_fade", T.IntegerType()),
    T.StructField("comeback", T.BooleanType()), T.StructField("comeback_hour", T.IntegerType()),
    T.StructField("secondary_peak_ratio", T.DoubleType()), T.StructField("time_between_peaks", T.IntegerType()),
    T.StructField("n_waves", T.IntegerType()),
])


def curve_udf(pdf):
    import pandas as pd
    import numpy as np
    n = int(pdf["observed_hours"].iloc[0])
    counts = np.zeros(n)
    for h, a in zip(pdf["hour_idx"], pdf["articles"]):
        if 0 <= h < n:
            counts[int(h)] = a
    res = analyze_curve(counts, **CURVE_CFG)
    res["story_id"] = pdf["story_id"].iloc[0]
    return pd.DataFrame([res])[[f.name for f in CURVE_SCHEMA.fields]]

# COMMAND ----------

# ---------------------------------------------------------------
# 1. Story metadata from Silver events (all events of the story)
# ---------------------------------------------------------------
started = _utcnow()
ev = events_with_stories()          # refined stories (05b, D23)
types = [F.col(c) for c in ("actor1_type1", "actor1_type2", "actor2_type1", "actor2_type2")]
meta = ev.groupBy("story_id").agg(
    F.min("date_added_ts").alias("first_registered_ts"),
    F.max(F.col("is_historical_ref").cast("int")).alias("_hist"),
    F.count("*").alias("n_events"),
    F.mode("event_root_code").alias("event_root_code"),
    F.mode("quad_class").alias("quad_class"),
    F.mode("action_country").alias("action_country"),
    F.min("goldstein").alias("goldstein_min"),
    F.avg("goldstein").alias("goldstein_mean"),
    F.avg("avg_tone").alias("event_tone_mean"),
    *[F.max(F.array_contains(F.array(*types), t).cast("int")).alias(f"actor_{t.lower()}")
      for t in ("GOV", "BUS", "MIL", "CVL", "COP", "REB", "OPP", "JUD", "NGO", "IGO", "MED", "EDU")],
)

# ---------------------------------------------------------------
# 2. Articles with hours since story start
# ---------------------------------------------------------------
art = (spark.table(ART).where(~F.col("left_censored"))
       .join(meta.where(F.col("_hist") == 0).select("story_id", "first_registered_ts"), "story_id"))
first_article = art.groupBy("story_id").agg(F.min("mention_ts").alias("first_article_ts"))
starts = (first_article.join(meta.select("story_id", "first_registered_ts"), "story_id")
          .withColumn("t0", F.least("first_registered_ts", "first_article_ts"))
          .select("story_id", "t0"))
# End of loaded data as epoch seconds (last 15-min interval + 15 min), computed in Spark to avoid time-zone issues.
data_end_epoch = int(spark.table(ART).agg(F.unix_timestamp(F.max("mention_ts")) + 900).first()[0])
data_end = _dt.datetime.fromtimestamp(data_end_epoch, _dt.timezone.utc).replace(tzinfo=None)
print(f"Data ends at {data_end} UTC; stories starting after "
      f"{data_end - _dt.timedelta(hours=FOLLOW_UP_HOURS)} UTC are not fully observed")

art = (art.join(starts, "story_id")
          .withColumn("hour_idx", F.greatest(F.lit(0), F.floor(
              (F.unix_timestamp("mention_ts") - F.unix_timestamp("t0")) / 3600)).cast("int"))
          .where(F.col("hour_idx") < FOLLOW_UP_HOURS))

# ---------------------------------------------------------------
# 3. story_hourly (sparse: only hours with articles)
# ---------------------------------------------------------------
hourly = art.groupBy("story_id", "hour_idx").agg(
    F.count("*").alias("articles"), F.countDistinct("domain").alias("domains"),
    F.avg("doc_tone").alias("tone_mean"))
hourly.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(HOURLY)

# COMMAND ----------

# ---------------------------------------------------------------
# 4. story_summary: totals, observation window, eligibility, then curve labels for eligible stories
# ---------------------------------------------------------------
hourly = spark.table(HOURLY)
totals = art.groupBy("story_id").agg(
    F.count("*").alias("articles_7d"), F.countDistinct("domain").alias("domains_7d"),
    F.countDistinct("src_lang").alias("languages_7d"), F.avg("doc_tone").alias("article_tone_mean"),
    F.max("hour_idx").alias("last_hour"), F.countDistinct("hour_idx").alias("active_hours"))
peaks = hourly.groupBy("story_id").agg(F.max("articles").alias("peak_hour_articles"))

summary = (starts.join(totals, "story_id").join(peaks, "story_id").join(meta.drop("_hist"), "story_id")
    .withColumn("observed_hours", F.least(F.lit(FOLLOW_UP_HOURS), F.floor(
        (F.lit(data_end_epoch) - F.unix_timestamp("t0")) / 3600)).cast("int"))
    .withColumn("fully_observed", F.col("observed_hours") >= FOLLOW_UP_HOURS)
    .withColumn("eligible", (F.col("articles_7d") >= ELIGIBLE_MIN_ARTICLES) & (F.col("peak_hour_articles") >= ELIGIBLE_MIN_PEAK))
    .withColumn("lifespan_hours", F.col("last_hour") + 1)
    .withColumn("lifespan_class", F.when(F.col("lifespan_hours") <= 6, "flash")
                                   .when(F.col("lifespan_hours") > 24, "sustained").otherwise("medium"))
    .withColumn("start_date", F.to_date("t0"))
    .withColumn("start_hour_utc", F.hour("t0"))
    .withColumn("start_dow", F.dayofweek("t0"))          # 1 = Sunday ... 7 = Saturday
    .withColumn("fold_week", F.floor(F.datediff(F.to_date("t0"), F.lit(COVERAGE_START)) / 7).cast("int")))

curves = (hourly.join(summary.where("eligible").select("story_id", "observed_hours"), "story_id")
                .groupBy("story_id").applyInPandas(curve_udf, schema=CURVE_SCHEMA))
summary = summary.join(curves, "story_id", "left")
summary.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(SUMMARY)

# COMMAND ----------

# ---------------------------------------------------------------
# 5. Counts for the report
# ---------------------------------------------------------------
s = spark.table(SUMMARY).agg(
    F.count("*").alias("stories"),
    F.sum(F.col("eligible").cast("int")).alias("eligible"),
    F.sum((F.col("eligible") & F.col("fully_observed")).cast("int")).alias("eligible_full"),
    F.sum((F.col("eligible") & F.col("fully_observed") & F.col("faded")).cast("int")).alias("faded"),
    F.sum((F.col("eligible") & F.col("fully_observed") & F.col("comeback")).cast("int")).alias("comebacks"),
    F.sum((F.col("articles_7d") == 1).cast("int")).alias("single_article"),
).first()
record_dq(NOTEBOOK, "gold", "G-ELIG", "Stories eligible for ML (>=10 articles, >=3 at peak)", s.stories, s.eligible, "select")
record_dq(NOTEBOOK, "gold", "G-OBS", "Eligible stories with full 7-day follow-up", s.eligible, s.eligible_full, "select")
record_dq(NOTEBOOK, "gold", "G-FADE", "Fully observed eligible stories that faded", s.eligible_full, s.faded, "label")
record_dq(NOTEBOOK, "gold", "G-CB", "Faded stories that came back (comeback = 1)", s.faded, s.comebacks, "label")
log_runs([{"notebook": NOTEBOOK, "dataset": "gold", "day": None, "status": "SUCCESS", "started_at": started,
           "rows_written": s.stories, "message": f"data_end={data_end}"}])

display(spark.createDataFrame([
    ("Stories with articles", f"{s.stories:,}"),
    ("Stories with exactly 1 article", f"{s.single_article:,} ({100 * s.single_article / max(s.stories, 1):.1f}%)"),
    ("Eligible stories", f"{s.eligible:,} ({100 * s.eligible / max(s.stories, 1):.2f}%)"),
    ("Eligible + fully observed (labelled)", f"{s.eligible_full:,}"),
    ("... of which faded", f"{s.faded:,} ({100 * s.faded / max(s.eligible_full, 1):.1f}%)"),
    ("... of faded, came back", f"{s.comebacks:,} ({100 * s.comebacks / max(s.faded, 1):.1f}% = comeback base rate)"),
], "metric string, value string"))

# COMMAND ----------

# MAGIC %md ## Sanity check: lifespan classes and a few comeback curves

# COMMAND ----------

display(spark.table(SUMMARY).groupBy("lifespan_class").agg(
    F.count("*").alias("stories"), F.round(F.avg("articles_7d"), 1).alias("avg_articles")).orderBy("lifespan_class"))

examples = (spark.table(SUMMARY).where("comeback AND fully_observed")
            .orderBy(F.desc("articles_7d")).select("story_id").limit(3))
display(spark.table(HOURLY).join(examples, "story_id").orderBy("story_id", "hour_idx"))
