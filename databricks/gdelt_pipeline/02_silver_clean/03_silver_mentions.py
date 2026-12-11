# Databricks notebook source
# MAGIC %md
# MAGIC # 03_silver_mentions — Bronze mentions → `gdelt_silver.mentions` + `gdelt_silver.story_articles`
# MAGIC
# MAGIC Run **after** `02_silver_events` for the same (or a later) date range.
# MAGIC
# MAGIC | Rule | What happens |
# MAGIC | --- | --- |
# MAGIC | M1 | Exact duplicate rows dropped (same event, URL, sentence, offsets…) |
# MAGIC | M2 | Only `MentionType = 1` (web news) kept |
# MAGIC | M3 | `url_norm`: normalised article URL |
# MAGIC | M6 | Mention earlier than its event time − 1 h, or unparseable timestamps → dropped |
# MAGIC | M4 | Sentence collapse: one row per (event, url_norm), earliest mention; `n_sentences` kept |
# MAGIC | M7 | `left_censored` = event not in `silver.events` (registered before Jun 15) |
# MAGIC | M5 | `story_articles`: one row per (story, url_norm), earliest time — **the attention unit** (rebuilt over all days) |

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-06-28", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import Window

NOTEBOOK = "03_silver_mentions"
SRC, DST, ART = f"{BRONZE}.mentions", f"{SILVER}.mentions", f"{SILVER}.story_articles"
MAP = f"{SILVER}.event_story_map"

# COMMAND ----------

def tcast(col, typ):
    return F.expr(f"try_cast(`{col}` AS {typ})")


def type_mentions(bronze):
    """M1 + M2 + M3 + typing. Returns one row per distinct raw mention (sentence level)."""
    df = bronze.dropDuplicates(RAW_COLUMNS["mentions"])                         # M1
    df = df.where(F.col("MentionType") == "1")                                    # M2
    return df.select(
        tcast("GLOBALEVENTID", "BIGINT").alias("global_event_id"),
        F.expr("try_to_timestamp(EventTimeDate, 'yyyyMMddHHmmss')").alias("event_ts"),
        F.expr("try_to_timestamp(MentionTimeDate, 'yyyyMMddHHmmss')").alias("mention_ts"),
        F.col("MentionSourceName").alias("source_name"),
        F.col("MentionIdentifier").alias("url"),
        url_norm(F.col("MentionIdentifier")).alias("url_norm"),                   # M3
        tcast("SentenceID", "INT").alias("sentence_id"),
        tcast("InRawText", "INT").alias("in_raw_text"),
        tcast("Confidence", "INT").alias("confidence"),
        tcast("MentionDocLen", "INT").alias("doc_len"),
        tcast("MentionDocTone", "DOUBLE").alias("doc_tone"),
        F.col("MentionDocTranslationInfo").isNotNull().alias("is_translated"),
        F.coalesce(F.regexp_extract("MentionDocTranslationInfo", r"srclc:([a-z]+)", 1), F.lit("")).alias("src_lang"),
        "_ingest_date",
    ).withColumn("src_lang", F.when(F.col("src_lang") == "", F.lit("eng")).otherwise(F.col("src_lang"))) \
     .withColumn("domain", url_domain(F.col("url_norm")))


def valid_time(df):
    """M6: drop rows with unusable timestamps or mentions > 1 h before the event was registered."""
    return df.where(F.col("global_event_id").isNotNull() & F.col("url_norm").isNotNull()
                    & F.col("event_ts").isNotNull() & F.col("mention_ts").isNotNull()
                    & (F.col("mention_ts") >= F.col("event_ts") - F.expr("INTERVAL 1 HOUR")))


def collapse_sentences(df):
    """M4: one row per (event, url_norm); earliest mention wins, sentence count kept."""
    w = Window.partitionBy("global_event_id", "url_norm").orderBy("mention_ts", "sentence_id")
    return (df.withColumn("n_sentences", F.count("*").over(Window.partitionBy("global_event_id", "url_norm")))
              .withColumn("max_confidence", F.max("confidence").over(Window.partitionBy("global_event_id", "url_norm")))
              .withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn", "sentence_id"))

# COMMAND ----------

# ---------------------------------------------------------------
# Run: silver.mentions for the window
# ---------------------------------------------------------------
started = _utcnow()
window_filter = F.col("_ingest_date").between(START_DATE, END_DATE)
bronze = spark.table(SRC).where(window_filter & F.col("_is_valid"))

typed = type_mentions(bronze)
mentions = collapse_sentences(valid_time(typed))

story_map = spark.table(MAP).select("global_event_id", "story_id")
mentions = (mentions.join(story_map, "global_event_id", "left")
                    .withColumn("left_censored", F.col("story_id").isNull())          # M7
                    .withColumn("story_id", F.coalesce("story_id",
                                F.concat(F.lit("ev_"), F.col("global_event_id").cast("string")))))

# M4 across windows: an (event, url) already stored for an earlier day is not stored again
if spark.catalog.tableExists(DST):
    earlier = spark.table(DST).where(F.col("_ingest_date") < START_DATE).select("global_event_id", "url_norm")
    mentions = mentions.join(earlier, ["global_event_id", "url_norm"], "left_anti")

overwrite_window(mentions, DST)

# COMMAND ----------

# ---------------------------------------------------------------
# Data-quality counts
# ---------------------------------------------------------------
b = bronze.agg(F.count("*").alias("n"), F.sum((F.col("MentionType") != "1").cast("int")).alias("non_web")).first()
distinct_n = bronze.select(*RAW_COLUMNS["mentions"]).distinct().count()
typed_n = type_mentions(bronze).count()
valid_n = valid_time(type_mentions(bronze)).count()
out = spark.table(DST).where(window_filter).agg(
    F.count("*").alias("n"), F.sum(F.col("left_censored").cast("int")).alias("lc"),
    F.sum("n_sentences").alias("sentences")).first()

record_dq(NOTEBOOK, "mentions", "M1", "Exact duplicate rows dropped", b.n, b.n - distinct_n, "drop")
record_dq(NOTEBOOK, "mentions", "M2", "Non-web mentions (MentionType != 1) dropped", distinct_n, distinct_n - typed_n, "drop")
record_dq(NOTEBOOK, "mentions", "M6", "Unparseable or too-early timestamps dropped", typed_n, typed_n - valid_n, "drop")
record_dq(NOTEBOOK, "mentions", "M4", "Extra sentences of the same article collapsed (incl. earlier days)", valid_n, valid_n - out.n, "collapse")
record_dq(NOTEBOOK, "mentions", "M7", "Mentions of events registered before coverage start", out.n, out.lc or 0, "flag")
print(f"silver.mentions: {b.n:,} raw rows -> {out.n:,} event-article rows")

# COMMAND ----------

# ---------------------------------------------------------------
# M5: story_articles — rebuilt from all of silver.mentions (cross-day safe)
# One row per (story, article): first time the article mentioned any event of the story.
# ---------------------------------------------------------------
story_articles = build_story_articles(spark.table(DST))   # helper in 00_config (05b rebuilds it with refined stories)
story_articles.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(ART)

a = spark.table(ART).agg(F.count("*").alias("n"), F.countDistinct("story_id").alias("stories")).first()
total_m = spark.table(DST).count()
record_dq(NOTEBOOK, "mentions", "M5", "Event-article rows merged into story-article rows (all days)", total_m, total_m - a.n, "collapse")
log_runs([{"notebook": NOTEBOOK, "dataset": "mentions", "day": d, "status": "SUCCESS", "started_at": started,
           "rows_written": None, "message": f"window {START_DATE}..{END_DATE}"} for d in days_in_range()])
print(f"silver.story_articles: {a.n:,} story-article rows across {a.stories:,} stories")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sanity checks
# MAGIC 1. Share of mentions whose event is in `silver.events` (Phase 2 saw 99%; early June will be lower because of
# MAGIC    events registered before Jun 15).
# MAGIC 2. Stories with the most distinct articles.

# COMMAND ----------

display(spark.table(DST).where(window_filter).groupBy("_ingest_date")
        .agg(F.count("*").alias("event_articles"),
             F.round(100 * F.avg((~F.col("left_censored")).cast("int")), 2).alias("pct_linked_to_events"),
             F.round(F.avg("n_sentences"), 2).alias("avg_sentences_per_article"))
        .orderBy("_ingest_date"))

display(spark.table(ART).groupBy("story_id")
        .agg(F.count("*").alias("articles"), F.countDistinct("domain").alias("domains"),
             F.min("mention_ts").alias("first_seen"), F.max("mention_ts").alias("last_seen"))
        .orderBy(F.desc("articles")).limit(20))
