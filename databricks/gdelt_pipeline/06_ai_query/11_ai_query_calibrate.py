# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 11_ai_query_calibrate — an LLM judges samples so the TF-IDF thresholds are chosen from evidence (D23)
# MAGIC
# MAGIC Two thresholds decide what counts as "the same story":
# MAGIC
# MAGIC | Threshold | Used in | Question the LLM answers |
# MAGIC | --- | --- | --- |
# MAGIC | `STORY_SIM_MIN` | `05b` (split key groups) | Do these two groups of headlines report the same happening? |
# MAGIC | `THREAD_SAME_SIM` | `06b` (comebacks) | Is the comeback the same story as the first wave, or a different event? And what brought it back? (Q8) |
# MAGIC
# MAGIC **Method.** Sample pairs stratified by cosine (so every similarity range is judged), ask `ai_query()` for a
# MAGIC one-word verdict, store every answer in `gdelt_ops` (no second charge on re-runs), then compute precision /
# MAGIC recall / F1 for each candidate threshold. Results are re-weighted by how common each cosine range really is.
# MAGIC Pick the threshold with the best F1, put it in `00_config`, then re-run `05b` with `recompute = false`
# MAGIC (only the clustering is redone) and the Gold notebooks.
# MAGIC
# MAGIC **Text the LLM sees.** GDELT has no titles, so we show the headline slug from each article URL
# MAGIC (e.g. "pakistan accuses suspended provincial government of colluding with militants") plus actors, place, date.
# MAGIC
# MAGIC **If `ai_query` is not available** on this workspace: run part 0, download the sample table, fill the `label`
# MAGIC column by hand (SAME / DIFFERENT), upload the CSV to a volume and set `manual_labels_csv`.

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-11-14", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")
dbutils.widgets.text("endpoint", "databricks-meta-llama-3-3-70b-instruct", "Model serving endpoint for ai_query")
dbutils.widgets.text("per_bucket", "40", "Pairs judged per cosine bucket (part A)")
dbutils.widgets.text("comebacks", "300", "Comebacks judged (part B)")
dbutils.widgets.dropdown("part", "A", ["A", "B"], "A = story pairs (after 05b), B = comebacks (after 06b)")
dbutils.widgets.text("manual_labels_csv", "", "Optional: CSV with pair_id,label if ai_query is unavailable")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import Window

NOTEBOOK = "11_ai_query_calibrate"
EP = dbutils.widgets.get("endpoint").strip()
PER_BUCKET = int(dbutils.widgets.get("per_bucket"))
N_CB = int(dbutils.widgets.get("comebacks"))
PART = dbutils.widgets.get("part")
MANUAL = dbutils.widgets.get("manual_labels_csv").strip()
SEED = 42
LABELS_A, LABELS_B = f"{OPS}.ai_labels_story_pairs", f"{OPS}.ai_labels_comebacks"
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 19)]          # 0.05 .. 0.90


def with_headline(df, url="url_norm"):
    """Longest URL path segment with dashes turned into spaces: a stand-in for the headline."""
    path = F.regexp_replace(F.regexp_replace(F.col(url), r"^[^/]*", ""), r"[?#].*$", "")
    seg = F.expr("array_max(transform(split(_p, '/'), x -> named_struct('l', length(x), 's', x))).s")
    return (df.withColumn("_p", path).withColumn("_seg", seg)
              .withColumn("headline", F.trim(F.regexp_replace(
                  F.regexp_replace("_seg", r"\.(html?|php|aspx?|cms|shtml)$", ""), r"[-_+]+", " ")))
              .drop("_p", "_seg"))


def ask(view, prompt_col, out_col):
    """ai_query over a temp view; returns the view's rows plus out_col (upper-cased answer) and an error column."""
    return spark.sql(f"""
        SELECT *, upper(trim(r.result)) AS {out_col}, r.errorMessage AS ai_error
        FROM (SELECT *, ai_query('{EP}', {prompt_col},
                                 modelParameters => named_struct('max_tokens', 20, 'temperature', 0.0),
                                 failOnError => false) AS r
              FROM {view})""").drop("r")


def threshold_table(df, score, truth, weight):
    """Weighted precision / recall / F1 of `score >= t` against truth (1/0) for each candidate t."""
    rows = []
    for t in THRESHOLDS:
        r = df.agg(
            F.sum(F.when((F.col(score) >= t) & (F.col(truth) == 1), F.col(weight)).otherwise(0)).alias("tp"),
            F.sum(F.when((F.col(score) >= t) & (F.col(truth) == 0), F.col(weight)).otherwise(0)).alias("fp"),
            F.sum(F.when((F.col(score) < t) & (F.col(truth) == 1), F.col(weight)).otherwise(0)).alias("fn")).first()
        tp, fp, fn = r.tp or 0.0, r.fp or 0.0, r.fn or 0.0
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        rows.append((t, round(p, 3), round(rc, 3), round(2 * p * rc / (p + rc), 3) if p + rc else 0.0))
    out = spark.createDataFrame(rows, "threshold double, precision double, recall double, f1 double")
    best = max(rows, key=lambda x: (x[3], x[1]))
    return out, best

# COMMAND ----------

# MAGIC %md ## 0. Does ai_query work here?

# COMMAND ----------

try:
    print(spark.sql(f"SELECT ai_query('{EP}', 'Reply with the single word OK.') AS r").first().r)
    AI_OK = True
except Exception as e:                                    # endpoint missing or AI functions disabled
    AI_OK = False
    print(f"ai_query failed: {str(e)[:300]}\nUse manual labels (see the top of this notebook).")

# COMMAND ----------

# MAGIC %md ## A. Story pairs (after `05b`): calibrate `STORY_SIM_MIN`

# COMMAND ----------

if PART == "A":
    pairs = (spark.table(f"{SILVER}.story_pair_sims").where("shared_articles = 0")      # shared article = always linked
             .withColumn("bucket", F.least(F.floor(F.col("cosine") * 10), F.lit(9)).cast("int")))
    pop = pairs.groupBy("bucket").count().withColumnRenamed("count", "bucket_pairs")
    w = Window.partitionBy("bucket").orderBy(F.rand(SEED))
    sample = (pairs.withColumn("_r", F.row_number().over(w)).where(F.col("_r") <= PER_BUCKET).drop("_r")
                   .withColumn("pair_id", F.concat_ws("_", "e1", "e2")))

    ment = with_headline(spark.table(f"{SILVER}.mentions").select("global_event_id", "url_norm").distinct())
    heads = (ment.where(F.length("headline") >= 15).groupBy("global_event_id")
                 .agg(F.slice(F.collect_set("headline"), 1, 3).alias("heads")))
    ev = spark.table(f"{SILVER}.events").select("global_event_id", "event_date", "actor1_name", "actor2_name",
                                                  "event_root_code", "action_geo_fullname")
    s = (sample.join(heads.withColumnRenamed("global_event_id", "e1").withColumnRenamed("heads", "heads1"), "e1")
               .join(heads.withColumnRenamed("global_event_id", "e2").withColumnRenamed("heads", "heads2"), "e2")
               .join(ev.withColumnRenamed("global_event_id", "e1"), "e1")
               .withColumn("prompt", F.concat(
                   F.lit("Two groups of news headlines (taken from article web addresses, may be cut short) were coded "
                         "with the same date, actors, action type and place: "), F.col("event_date").cast("string"), F.lit(", "),
                   F.coalesce("actor1_name", F.lit("?")), F.lit(" / "), F.coalesce("actor2_name", F.lit("?")), F.lit(", "),
                   F.coalesce("action_geo_fullname", F.lit("?")), F.lit(".\nGroup A:\n- "), F.array_join("heads1", "\n- "),
                   F.lit("\nGroup B:\n- "), F.array_join("heads2", "\n- "),
                   F.lit("\nDo A and B report the same real-world happening (the same incident, meeting, announcement, "
                         "case or decision)? Answer with one word: SAME or DIFFERENT."))))

    done = spark.table(LABELS_A).select("pair_id") if spark.catalog.tableExists(LABELS_A) else None
    todo = s.join(done, "pair_id", "left_anti") if done is not None else s
    if MANUAL:
        lab = (spark.read.option("header", True).csv(MANUAL).select("pair_id", F.upper(F.trim("label")).alias("answer"))
               .join(s, "pair_id").withColumn("ai_error", F.lit(None).cast("string")).withColumn("labeller", F.lit("human")))
        lab.write.mode("append").option("mergeSchema", "true").saveAsTable(LABELS_A)
    elif AI_OK and todo.limit(1).count():
        todo.createOrReplaceTempView("todo_pairs")
        ask("todo_pairs", "prompt", "answer").withColumn("labeller", F.lit(EP)) \
            .write.mode("append").option("mergeSchema", "true").saveAsTable(LABELS_A)
    elif not AI_OK:
        print("Label these by hand (download as CSV, add a 'label' column):")
        display(s.select("pair_id", "cosine", "heads1", "heads2"))

    if spark.catalog.tableExists(LABELS_A):
        lab = (spark.table(LABELS_A).where(F.col("answer").rlike("SAME|DIFFERENT"))
               .withColumn("truth", F.col("answer").startswith("SAME").cast("int"))
               .join(pop, "bucket").join(spark.table(LABELS_A).groupBy("bucket").count().withColumnRenamed("count", "judged"), "bucket")
               .withColumn("weight", F.col("bucket_pairs") / F.col("judged")))
        print(f"Judged pairs: {lab.count():,}")
        display(lab.groupBy("bucket").agg(F.count("*").alias("judged"), F.round(F.avg("truth"), 2).alias("share_same"))
                   .orderBy("bucket"))
        table, best = threshold_table(lab, "cosine", "truth", "weight")
        display(table)
        print(f"Best F1 {best[3]} at cosine >= {best[0]} (precision {best[1]}, recall {best[2]}). "
              f"Current STORY_SIM_MIN = {STORY_SIM_MIN}.")
        record_dq(NOTEBOOK, "events", "CAL-A", f"Story pairs judged by {EP}; best threshold {best[0]} (F1 {best[3]})",
                  lab.count(), int(lab.agg(F.sum("truth")).first()[0] or 0), "calibrate")
        display(lab.select("bucket", "cosine", "answer", "heads1", "heads2").orderBy(F.rand(SEED)).limit(20))

# COMMAND ----------

# MAGIC %md ## B. Comebacks (after `06b`): calibrate `THREAD_SAME_SIM` and classify what brought the story back (Q8)

# COMMAND ----------

if PART == "B":
    TRIGGERS = ["NEW_DEVELOPMENT", "OFFICIAL_ACTION", "COURT_OR_INVESTIGATION", "ANNIVERSARY", "REACTION",
                "ESCALATION", "OTHER"]
    cbs = (spark.table(f"{GOLD}.thread_comeback_sim").where(F.col("comeback_similarity").isNotNull())
           .join(spark.table(f"{GOLD}.thread_episodes").where("labelled")
                 .select("episode_id", "thread_id", "start_day", "fade_start_day", "comeback_day",
                         "actor1_name", "actor2_name", "location_name", "is_us"), "episode_id")
           .withColumn("bucket", F.least(F.floor(F.col("comeback_similarity") * 10), F.lit(9)).cast("int")))
    pop = cbs.groupBy("bucket").count().withColumnRenamed("count", "bucket_n")
    per = max(1, N_CB // 10)
    sample = (cbs.withColumn("_r", F.row_number().over(Window.partitionBy("bucket").orderBy(F.rand(SEED))))
                 .where(F.col("_r") <= per).drop("_r"))

    daily = spark.table(f"{GOLD}.thread_daily").select("thread_id", "episode_id", "day", "day_idx")
    art = with_headline(spark.table(f"{SILVER}.story_articles").select("story_id", "url_norm", "mention_ts")
                        .join(spark.table(f"{GOLD}.story_thread_map"), "story_id")
                        .withColumn("day", F.to_date("mention_ts")))
    art = (art.join(daily, ["thread_id", "day"]).join(sample.select("episode_id", "fade_start_day", "comeback_day"), "episode_id")
              .where(F.length("headline") >= 15)
              .withColumn("wave", F.when(F.col("day_idx") < F.col("fade_start_day"), F.lit("w1"))
                                   .when(F.col("day_idx").between(F.col("comeback_day"), F.col("comeback_day") + 2), F.lit("w2"))))
    heads = (art.where(F.col("wave").isNotNull()).groupBy("episode_id")
                .pivot("wave", ["w1", "w2"]).agg(F.slice(F.collect_set("headline"), 1, 5)))
    s = sample.join(heads, "episode_id").where((F.size("w1") > 0) & (F.size("w2") > 0))
    s = s.withColumn("prompt", F.concat(
        F.lit("News coverage about "), F.coalesce("actor1_name", F.lit("?")), F.lit(" / "),
        F.coalesce("actor2_name", F.lit("?")), F.lit(" in "), F.coalesce("location_name", F.lit("?")),
        F.lit(" faded and then rose again. Headlines come from article web addresses and may be cut short.\n"
              "First wave:\n- "), F.array_join("w1", "\n- "),
        F.lit("\nComeback, "), (F.col("comeback_day") - F.col("fade_start_day")).cast("string"),
        F.lit(" days after it faded:\n- "), F.array_join("w2", "\n- "),
        F.lit("\nAnswer on one line as LABEL|TRIGGER. LABEL is SAME if the comeback continues the same story or "
              "case, DIFFERENT if it is a separate event that merely involves the same actors or place. TRIGGER is "
              "what brought it back, one of: " + ", ".join(TRIGGERS) + " (use NONE when LABEL is DIFFERENT).")))

    done = spark.table(LABELS_B).select("episode_id") if spark.catalog.tableExists(LABELS_B) else None
    todo = s.join(done, "episode_id", "left_anti") if done is not None else s
    if AI_OK and todo.limit(1).count():
        todo.createOrReplaceTempView("todo_cb")
        ask("todo_cb", "prompt", "answer").withColumn("labeller", F.lit(EP)) \
            .write.mode("append").option("mergeSchema", "true").saveAsTable(LABELS_B)
    elif not AI_OK:
        display(s.select("episode_id", "comeback_similarity", "w1", "w2"))

    if spark.catalog.tableExists(LABELS_B):
        lab = (spark.table(LABELS_B)
               .withColumn("label", F.split("answer", r"\|").getItem(0))
               .withColumn("trigger", F.regexp_replace(F.split("answer", r"\|").getItem(1), r"[^A-Z_]", ""))
               .where(F.col("label").isin("SAME", "DIFFERENT"))
               .withColumn("truth", (F.col("label") == "SAME").cast("int"))
               .join(pop, "bucket").join(spark.table(LABELS_B).groupBy("bucket").count().withColumnRenamed("count", "judged"), "bucket")
               .withColumn("weight", F.col("bucket_n") / F.col("judged")))
        print(f"Judged comebacks: {lab.count():,}")
        table, best = threshold_table(lab, "comeback_similarity", "truth", "weight")
        display(table)
        print(f"Best F1 {best[3]} at cosine >= {best[0]} (precision {best[1]}, recall {best[2]}). "
              f"Current THREAD_SAME_SIM = {THREAD_SAME_SIM}.")
        same_share = lab.agg((F.sum(F.col("truth") * F.col("weight")) / F.sum("weight")).alias("s")).first().s
        print(f"Estimated share of all comebacks that are the same story: {100 * (same_share or 0):.1f}%")
        record_dq(NOTEBOOK, "gold", "CAL-B", f"Comebacks judged by {EP}; best threshold {best[0]} (F1 {best[3]})",
                  lab.count(), int(lab.agg(F.sum("truth")).first()[0] or 0), "calibrate")
        # Q8: what brings a story back (same-story comebacks only), US vs elsewhere
        display(lab.where("truth = 1").groupBy("trigger", "is_us").agg(F.sum("weight").alias("weighted_comebacks"))
                   .orderBy(F.desc("weighted_comebacks")))
        display(lab.select("bucket", "comeback_similarity", "answer", "w1", "w2").orderBy(F.rand(SEED)).limit(20))