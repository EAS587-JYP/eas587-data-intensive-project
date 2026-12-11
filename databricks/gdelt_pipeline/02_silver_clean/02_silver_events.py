# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02_silver_events — Bronze events → `gdelt_silver.events` + `gdelt_silver.event_story_map`
# MAGIC
# MAGIC For `start_date`..`end_date` (Bronze `_ingest_date`, i.e. the day the event was added to GDELT):
# MAGIC
# MAGIC | Rule | What happens |
# MAGIC | --- | --- |
# MAGIC | E1 | Exact duplicate rows dropped |
# MAGIC | E2 | Duplicate GLOBALEVENTID: keep earliest DATEADDED, also against days already in Silver |
# MAGIC | E3 | Typing + range checks (dates, Goldstein, tone, QuadClass, root code, lat/long); bad values → null + `dq_flags` |
# MAGIC | E5 | `is_historical_ref` when SQLDATE is > 30 days before DATEADDED |
# MAGIC | E4 | `story_id` = hash(SQLDATE, actor pair in either order, EventRootCode, location key). Merged only if the key is specific: two different actors, or one actor at city level. Historical refs and generic keys (e.g. USA-USA at country level) keep their own id (`ev_<id>`) |
# MAGIC
# MAGIC Re-running a date range replaces it (no duplicates). Counts per rule go to `gdelt_ops.dq_results`.

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-06-28", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import Window

NOTEBOOK = "02_silver_events"
SRC, DST, MAP = f"{BRONZE}.events", f"{SILVER}.events", f"{SILVER}.event_story_map"
HISTORICAL_LAG_DAYS = 30

# COMMAND ----------

# ---------------------------------------------------------------
# Transformation (pure function of the Bronze window -> typed, flagged, clustered events)
# ---------------------------------------------------------------
def tcast(col, typ):
    return F.expr(f"try_cast(`{col}` AS {typ})")


def transform_events(bronze):
    raw_cols = RAW_COLUMNS["events"]

    # E1: exact duplicates over all source columns
    df = bronze.dropDuplicates(raw_cols)

    # E3: typing
    df = df.select(
        tcast("GLOBALEVENTID", "BIGINT").alias("global_event_id"),
        F.to_date(F.expr("try_to_timestamp(SQLDATE, 'yyyyMMdd')")).alias("event_date"),
        F.expr("try_to_timestamp(DATEADDED, 'yyyyMMddHHmmss')").alias("date_added_ts"),
        *[F.col(f"Actor{n}{s}").alias(f"actor{n}_{t}") for n in (1, 2) for s, t in [
            ("Code", "code"), ("Name", "name"), ("CountryCode", "country"),
            ("KnownGroupCode", "known_group"), ("Type1Code", "type1"), ("Type2Code", "type2")]],
        tcast("IsRootEvent", "INT").alias("is_root_event"),
        F.col("EventCode").alias("event_code"),
        F.col("EventBaseCode").alias("event_base_code"),
        F.col("EventRootCode").alias("event_root_code"),
        tcast("QuadClass", "INT").alias("quad_class"),
        tcast("GoldsteinScale", "DOUBLE").alias("goldstein"),
        tcast("NumMentions", "INT").alias("num_mentions"),
        tcast("NumSources", "INT").alias("num_sources"),
        tcast("NumArticles", "INT").alias("num_articles"),
        tcast("AvgTone", "DOUBLE").alias("avg_tone"),
        tcast("ActionGeo_Type", "INT").alias("action_geo_type"),
        F.col("ActionGeo_FullName").alias("action_geo_fullname"),
        F.col("ActionGeo_CountryCode").alias("action_country"),
        F.col("ActionGeo_ADM1Code").alias("action_adm1"),
        tcast("ActionGeo_Lat", "DOUBLE").alias("action_lat"),
        tcast("ActionGeo_Long", "DOUBLE").alias("action_long"),
        F.col("ActionGeo_FeatureID").alias("action_feature_id"),
        F.col("SOURCEURL").alias("source_url"),
        url_norm(F.col("SOURCEURL")).alias("source_url_norm"),
        "_ingest_date", "_source_file",
    )

    # E3: range checks -> null the bad value and record a flag
    checks = {
        "bad_event_id": F.col("global_event_id").isNull(),
        "bad_event_date": F.col("event_date").isNull(),
        "bad_date_added": F.col("date_added_ts").isNull(),
        "bad_goldstein": ~F.col("goldstein").between(-10, 10),
        "bad_avg_tone": ~F.col("avg_tone").between(-100, 100),
        "bad_quad_class": ~F.col("quad_class").between(1, 4),
        "bad_root_code": ~F.col("event_root_code").rlike(r"^(0[1-9]|1[0-9]|20)$"),
        "bad_lat_long": ~(F.col("action_lat").between(-90, 90) & F.col("action_long").between(-180, 180)),
    }
    flags = [F.when(cond, F.lit(name)) for name, cond in checks.items()]
    df = df.withColumn("dq_flags", F.filter(F.array(*flags), lambda x: x.isNotNull()))
    for col, flag in [("goldstein", "bad_goldstein"), ("avg_tone", "bad_avg_tone"),
                      ("quad_class", "bad_quad_class"), ("action_lat", "bad_lat_long"),
                      ("action_long", "bad_lat_long")]:
        df = df.withColumn(col, F.when(F.array_contains("dq_flags", flag), None).otherwise(F.col(col)))

    # E2: one row per GLOBALEVENTID inside the window (earliest DATEADDED, then earliest file)
    w = Window.partitionBy("global_event_id").orderBy(F.col("date_added_ts").asc_nulls_last(), "_source_file")
    df = df.where(F.col("global_event_id").isNotNull()) \
           .withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn")

    # E5: historical references
    df = df.withColumn(
        "is_historical_ref",
        F.coalesce(F.datediff(F.to_date("date_added_ts"), F.col("event_date")) > HISTORICAL_LAG_DAYS, F.lit(False)))

    # E4: story clustering
    loc_key = F.coalesce("action_feature_id", "action_adm1", "action_country")
    # A key is specific enough to merge events only if it names two different actors, or at least one actor
    # at city/landmark precision (ActionGeo_Type 3 = US city, 4 = world city). Same-actor pairs such as USA-USA
    # or COP-COP at country/state level are generic and would lump unrelated happenings together.
    two_actors = (F.col("actor1_code").isNotNull() & F.col("actor2_code").isNotNull()
                  & (F.col("actor1_code") != F.col("actor2_code")))
    one_actor_city = ((F.col("actor1_code").isNotNull() | F.col("actor2_code").isNotNull())
                      & F.col("action_geo_type").isin(3, 4))
    weak = ~F.coalesce(two_actors | one_actor_city, F.lit(False)) | loc_key.isNull()
    a1, a2 = F.coalesce("actor1_code", F.lit("")), F.coalesce("actor2_code", F.lit(""))
    key = F.concat_ws("|", F.col("event_date").cast("string"),
                      F.least(a1, a2), F.greatest(a1, a2),                      # actor pair in either order
                      F.coalesce("event_root_code", F.lit("")),                 # 2-digit root, e.g. 04 = Consult
                      F.coalesce(loc_key, F.lit("")))
    df = df.withColumn(
        "story_id",
        F.when(F.col("is_historical_ref") | weak | F.col("event_date").isNull(),
               F.concat(F.lit("ev_"), F.col("global_event_id").cast("string")))
         .otherwise(F.substring(F.sha2(key, 256), 1, 24)))
    return df

# COMMAND ----------

# ---------------------------------------------------------------
# Run
# ---------------------------------------------------------------
started = _utcnow()
window_filter = F.col("_ingest_date").between(START_DATE, END_DATE)
bronze = spark.table(SRC).where(window_filter & F.col("_is_valid"))
silver = transform_events(bronze)

# E2 across windows: drop ids already stored for earlier days
if spark.catalog.tableExists(DST):
    earlier_ids = spark.table(DST).where(F.col("_ingest_date") < START_DATE).select("global_event_id")
    silver = silver.join(earlier_ids, "global_event_id", "left_anti")

overwrite_window(silver, DST)
overwrite_window(spark.table(DST).where(window_filter)
                 .select("global_event_id", "story_id", "event_date", "_ingest_date"), MAP)

# COMMAND ----------

# ---------------------------------------------------------------
# Data-quality counts (read from the written tables; cheap)
# ---------------------------------------------------------------
rows_in = bronze.count()
distinct_rows = spark.table(SRC).where(window_filter & F.col("_is_valid")).select(*RAW_COLUMNS["events"]).distinct().count()
out = spark.table(DST).where(window_filter)
stats = out.agg(
    F.count("*").alias("n"),
    F.countDistinct("story_id").alias("stories"),
    F.sum(F.col("is_historical_ref").cast("int")).alias("hist"),
    F.sum(F.col("story_id").startswith("ev_").cast("int")).alias("unclustered"),
    *[F.sum(F.array_contains("dq_flags", f).cast("int")).alias(f) for f in
      ["bad_event_date", "bad_date_added", "bad_goldstein", "bad_avg_tone", "bad_quad_class", "bad_root_code", "bad_lat_long"]],
).first()

record_dq(NOTEBOOK, "events", "E1", "Exact duplicate rows dropped", rows_in, rows_in - distinct_rows, "drop")
record_dq(NOTEBOOK, "events", "E2", "Duplicate GLOBALEVENTID dropped (incl. earlier days)", distinct_rows, distinct_rows - stats.n, "drop")
for f in ["bad_event_date", "bad_date_added", "bad_goldstein", "bad_avg_tone", "bad_quad_class", "bad_root_code", "bad_lat_long"]:
    record_dq(NOTEBOOK, "events", "E3", f"Flag {f} (value set to null where applicable)", stats.n, stats[f] or 0, "flag")
record_dq(NOTEBOOK, "events", "E5", f"SQLDATE > {HISTORICAL_LAG_DAYS} days before DATEADDED (historical reference)", stats.n, stats.hist or 0, "flag")
record_dq(NOTEBOOK, "events", "E4", "Events merged into multi-event stories", stats.n, stats.n - stats.stories, "cluster")
record_dq(NOTEBOOK, "events", "E4b", "Events left unclustered (historical, or generic key: same/one actor without city-level location)", stats.n, stats.unclustered or 0, "own story")

log_runs([{"notebook": NOTEBOOK, "dataset": "events", "day": d, "status": "SUCCESS", "started_at": started,
           "message": f"window {START_DATE}..{END_DATE}"} for d in days_in_range()])
print(f"silver.events: {stats.n:,} events -> {stats.stories:,} stories ({stats.n / max(stats.stories, 1):.2f} events/story)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sanity checks
# MAGIC Biggest stories in the window (should look like real, recognisable happenings).

# COMMAND ----------

display(spark.table(DST).where(window_filter & ~F.col("story_id").startswith("ev_"))
        .groupBy("story_id").agg(F.count("*").alias("events"), F.first("event_date").alias("event_date"),
                                 F.first("actor1_name").alias("actor1"), F.first("actor2_name").alias("actor2"),
                                 F.first("event_code").alias("event_code"), F.first("action_geo_fullname").alias("where"))
        .orderBy(F.desc("events")).limit(20))