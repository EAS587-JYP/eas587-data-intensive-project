# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 04_silver_gkg — Bronze GKG → `gdelt_silver.gkg_docs`
# MAGIC
# MAGIC Run **after** `03_silver_mentions` for the same date range (rule G4 needs the mention URLs).
# MAGIC
# MAGIC | Rule | What happens |
# MAGIC | --- | --- |
# MAGIC | G3 | Only `SourceCollectionIdentifier = 1` (web) kept |
# MAGIC | G1 | Duplicate GKGRECORDID dropped |
# MAGIC | G2 | One row per normalised URL (earliest), also against earlier days |
# MAGIC | G4 | Only articles whose `url_norm` appears in `silver.mentions` kept |
# MAGIC | G5 | Parsing: themes, location countries, persons, orgs, 7 tone values, casualty counts, source language |
# MAGIC | G6 | `content_fp` fingerprint; `is_syndicated` when several URLs share it on the same day |

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-06-28", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import Window

NOTEBOOK = "04_silver_gkg"
SRC, DST, MENTIONS = f"{BRONZE}.gkg", f"{SILVER}.gkg_docs", f"{SILVER}.mentions"
COUNT_TYPES = ["KILL", "WOUND", "AFFECT", "ARREST", "KIDNAP"]
MAX_NAMES = 50   # cap persons/orgs arrays per article

# COMMAND ----------

def parse_gkg(df):
    """G5: parse the delimited GKG 2.1 fields with Spark SQL higher-order functions (no Python UDFs)."""
    e = F.expr
    parsed = df.select(
        F.col("GKGRECORDID").alias("gkg_record_id"),
        e("try_to_timestamp(DATE, 'yyyyMMddHHmmss')").alias("doc_ts"),
        F.col("SourceCommonName").alias("source_name"),
        F.col("DocumentIdentifier").alias("url"),
        url_norm(F.col("DocumentIdentifier")).alias("url_norm"),
        # V2Themes: THEME,offset;THEME,offset;...
        e("array_sort(array_distinct(filter(transform(split(coalesce(V2Themes, ''), ';'), x -> split(x, ',')[0]), t -> t != '')))").alias("themes"),
        # V2Locations: type#name#country#adm1#adm2#lat#long#feature#offset;...
        e("array_distinct(filter(transform(split(coalesce(V2Locations, ''), ';'), x -> try_element_at(split(x, '#'), 3)), c -> c IS NOT NULL AND c != ''))").alias("location_countries"),
        e(f"slice(array_distinct(filter(transform(split(coalesce(V2Persons, ''), ';'), x -> split(x, ',')[0]), p -> p != '')), 1, {MAX_NAMES})").alias("persons"),
        e(f"slice(array_distinct(filter(transform(split(coalesce(V2Organizations, ''), ';'), x -> split(x, ',')[0]), o -> o != '')), 1, {MAX_NAMES})").alias("orgs"),
        F.split(F.coalesce("V2Tone", F.lit("")), ",").alias("_tone"),
        F.col("V2Counts").alias("_counts"),
        F.col("V2Tone").alias("_v2tone"),
        F.coalesce(F.nullif(F.regexp_extract("TranslationInfo", r"srclc:([a-z]+)", 1), F.lit("")), F.lit("eng")).alias("src_lang"),
        F.col("TranslationInfo").isNotNull().alias("is_translated"),
        "_ingest_date",
    )
    tone_names = ["tone", "tone_positive", "tone_negative", "tone_polarity",
                  "activity_density", "self_group_density", "word_count"]
    for i, name in enumerate(tone_names):
        parsed = parsed.withColumn(name, e(f"try_cast(try_element_at(_tone, {i + 1}) AS DOUBLE)"))
    parsed = parsed.withColumn("word_count", F.col("word_count").cast("int"))
    # V2Counts: TYPE#number#objecttype#...;  -> summed number per casualty type
    for t in COUNT_TYPES:
        parsed = parsed.withColumn(
            f"{t.lower()}_count",
            e(f"aggregate(filter(transform(split(coalesce(_counts, ''), ';'), x -> split(x, '#')), a -> a[0] = '{t}'), "
              f"CAST(0 AS DOUBLE), (acc, a) -> acc + coalesce(try_cast(try_element_at(a, 2) AS DOUBLE), CAST(0 AS DOUBLE)))"))
    parsed = parsed.withColumn("theme_count", F.size("themes"))
    # G6: content fingerprint (same tone vector + word count + theme set = same text)
    fp = F.substring(F.sha2(F.concat_ws("|", F.coalesce("_v2tone", F.lit("")), F.array_join("themes", ",")), 256), 1, 24)
    parsed = parsed.withColumn("content_fp", F.when(F.col("tone").isNull() & (F.col("theme_count") == 0), None).otherwise(fp))
    return parsed.drop("_tone", "_counts", "_v2tone")

# COMMAND ----------

# ---------------------------------------------------------------
# Run
# ---------------------------------------------------------------
started = _utcnow()
window_filter = F.col("_ingest_date").between(START_DATE, END_DATE)
bronze = spark.table(SRC).where(window_filter & F.col("_is_valid"))

web = bronze.where(F.col("SourceCollectionIdentifier") == "1")                     # G3
web = web.dropDuplicates(["GKGRECORDID"])                                           # G1
docs = parse_gkg(web).where(F.col("url_norm").isNotNull())
w = Window.partitionBy("url_norm").orderBy(F.col("doc_ts").asc_nulls_last(), "gkg_record_id")
docs = docs.withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn")  # G2
if spark.catalog.tableExists(DST):
    earlier = spark.table(DST).where(F.col("_ingest_date") < START_DATE).select("url_norm")
    docs = docs.join(earlier, "url_norm", "left_anti")

linked_urls = spark.table(MENTIONS).where(window_filter).select("url_norm").distinct()
docs = docs.join(linked_urls, "url_norm", "left_semi")                               # G4

day_fp = Window.partitionBy(F.to_date("doc_ts"), "content_fp")
docs = docs.withColumn("is_syndicated", F.col("content_fp").isNotNull() & (F.count("*").over(day_fp) > 1))  # G6

overwrite_window(docs, DST)

# COMMAND ----------

# ---------------------------------------------------------------
# Data-quality counts
# ---------------------------------------------------------------
n_in = bronze.count()
n_web = bronze.where(F.col("SourceCollectionIdentifier") == "1").count()
n_ids = bronze.where(F.col("SourceCollectionIdentifier") == "1").select("GKGRECORDID").distinct().count()
n_urls = parse_gkg(bronze.where(F.col("SourceCollectionIdentifier") == "1").dropDuplicates(["GKGRECORDID"])) \
            .where(F.col("url_norm").isNotNull()).select("url_norm").distinct().count()
out = spark.table(DST).where(window_filter).agg(
    F.count("*").alias("n"), F.sum(F.col("is_syndicated").cast("int")).alias("synd"),
    F.sum((F.col("theme_count") == 0).cast("int")).alias("no_themes"),
    F.sum(F.col("tone").isNull().cast("int")).alias("no_tone")).first()

record_dq(NOTEBOOK, "gkg", "G3", "Non-web GKG records dropped", n_in, n_in - n_web, "drop")
record_dq(NOTEBOOK, "gkg", "G1", "Duplicate GKGRECORDID dropped", n_web, n_web - n_ids, "drop")
record_dq(NOTEBOOK, "gkg", "G2", "Duplicate articles (same normalised URL) dropped", n_ids, n_ids - n_urls, "drop")
record_dq(NOTEBOOK, "gkg", "G4", "Articles not linked to any mention dropped (incl. earlier-day duplicates)", n_urls, n_urls - out.n, "drop")
record_dq(NOTEBOOK, "gkg", "G5", "Linked articles with no themes", out.n, out.no_themes or 0, "flag")
record_dq(NOTEBOOK, "gkg", "G5b", "Linked articles with unparseable tone", out.n, out.no_tone or 0, "flag")
record_dq(NOTEBOOK, "gkg", "G6", "Articles flagged as syndicated copies", out.n, out.synd or 0, "flag")
log_runs([{"notebook": NOTEBOOK, "dataset": "gkg", "day": d, "status": "SUCCESS", "started_at": started,
           "message": f"window {START_DATE}..{END_DATE}"} for d in days_in_range()])
print(f"silver.gkg_docs: {n_in:,} raw GKG rows -> {out.n:,} linked articles")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sanity checks: top themes and casualty counts in the window

# COMMAND ----------

display(spark.table(DST).where(window_filter).select(F.explode("themes").alias("theme"))
        .groupBy("theme").count().orderBy(F.desc("count")).limit(25))
display(spark.table(DST).where(window_filter).agg(
    *[F.sum(f"{t.lower()}_count").alias(f"{t.lower()}_total") for t in COUNT_TYPES],
    F.round(F.avg("word_count")).alias("avg_words"), F.round(F.avg("tone"), 2).alias("avg_tone")))