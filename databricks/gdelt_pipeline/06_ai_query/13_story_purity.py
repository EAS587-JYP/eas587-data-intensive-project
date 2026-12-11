# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 13_story_purity — before/after check of the story fix (D23) with ai_query
# MAGIC
# MAGIC Audit C9 judged 30 stories by hand. This notebook asks the LLM the same question on a larger random sample,
# MAGIC for the **old key-level stories** (`story_key`, E4) and the **refined stories** (`story_id`, 05b):
# MAGIC *do all these headlines report one single happening?*
# MAGIC
# MAGIC Only stories with ≥ 2 events and ≥ 2 different source articles are sampled: single-article stories are one
# MAGIC happening by construction. Answers are stored in `gdelt_ops.ai_labels_story_purity` (re-runs only judge new
# MAGIC samples). Output: share of "one happening" with a 95% confidence interval, before vs after.

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-11-14", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")
dbutils.widgets.text("endpoint", "databricks-meta-llama-3-3-70b-instruct", "Model serving endpoint for ai_query")
dbutils.widgets.text("per_version", "150", "Stories judged per version (before / after)")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import math
from pyspark.sql import functions as F

NOTEBOOK = "13_story_purity"
EP = dbutils.widgets.get("endpoint").strip()
N = int(dbutils.widgets.get("per_version"))
SEED = 42
LABELS = f"{OPS}.ai_labels_story_purity"

path = F.regexp_replace(F.regexp_replace(F.col("source_url_norm"), r"^[^/]*", ""), r"[?#].*$", "")
ev = (events_with_stories().where(~F.col("story_key").startswith("ev_"))
      .withColumn("_p", path)
      .withColumn("_seg", F.expr("array_max(transform(split(_p, '/'), x -> named_struct('l', length(x), 's', x))).s"))
      .withColumn("headline", F.trim(F.regexp_replace(F.regexp_replace("_seg", r"\.(html?|php|aspx?|cms|shtml)$", ""),
                                                     r"[-_+]+", " ")))
      .select("story_key", "story_id", "global_event_id", "source_url_norm", "headline", "event_date",
              "actor1_name", "actor2_name", "action_geo_fullname"))


def stories(col, version):
    s = (ev.groupBy(F.col(col).alias("sid"))
           .agg(F.count("*").alias("events"), F.countDistinct("source_url_norm").alias("articles"),
                F.slice(F.collect_set(F.when(F.length("headline") >= 15, F.col("headline"))), 1, 5).alias("heads"),
                F.first("event_date").alias("event_date"), F.first("action_geo_fullname").alias("place"))
           .where("events >= 2 AND articles >= 2 AND size(heads) >= 2"))
    return s.orderBy(F.rand(SEED)).limit(N).withColumn("version", F.lit(version))


AFTER = f"after_{STORY_LINKAGE}"      # labels are stored per clustering version, so each fix is judged afresh
sample = stories("story_key", "before").unionByName(stories("story_id", AFTER))
sample = sample.withColumn("prompt", F.concat(
    F.lit("These news headlines (taken from article web addresses, may be cut short) were grouped as one story, "
          "dated "), F.col("event_date").cast("string"), F.lit(", place: "), F.coalesce("place", F.lit("?")),
    F.lit(".\n- "), F.array_join("heads", "\n- "),
    F.lit("\nDo ALL of them report the same single real-world happening (one incident, meeting, announcement, case "
          "or decision)? Different events in the same wider conflict or topic count as NO. Answer with one word: "
          "YES or NO.")))

# COMMAND ----------

done = spark.table(LABELS).select("version", "sid") if spark.catalog.tableExists(LABELS) else None
todo = sample.join(done, ["version", "sid"], "left_anti") if done is not None else sample
if todo.limit(1).count():
    todo.createOrReplaceTempView("todo_purity")
    spark.sql(f"""
        SELECT *, upper(trim(r.result)) AS answer, r.errorMessage AS ai_error
        FROM (SELECT *, ai_query('{EP}', prompt,
                                 modelParameters => named_struct('max_tokens', 5, 'temperature', 0.0),
                                 failOnError => false) AS r FROM todo_purity)""").drop("r") \
        .withColumn("labeller", F.lit(EP)).write.mode("append").option("mergeSchema", "true").saveAsTable(LABELS)

# COMMAND ----------

lab = (spark.table(LABELS).where(F.col("answer").rlike("^(YES|NO)"))
       .withColumn("one_happening", F.col("answer").startswith("YES").cast("int")))
rows = []
for r in lab.groupBy("version").agg(F.count("*").alias("n"), F.avg("one_happening").alias("p")).collect():
    half = 1.96 * math.sqrt(r.p * (1 - r.p) / r.n) if r.n else float("nan")
    rows.append((r.version, r.n, round(100 * r.p, 1), round(100 * max(0, r.p - half), 1), round(100 * min(1, r.p + half), 1)))
    record_dq(NOTEBOOK, "events", f"PURITY-{r.version}", f"Multi-article stories judged one happening by {EP} ({r.version} 05b)",
              r.n, int(round(r.p * r.n)), "validate")
display(spark.createDataFrame(rows, "version string, judged long, pct_one_happening double, ci95_low double, ci95_high double")
        .orderBy(F.desc("version")))
display(lab.select("version", "events", "articles", "answer", "heads").orderBy(F.rand(SEED)).limit(30))