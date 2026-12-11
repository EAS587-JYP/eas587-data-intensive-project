# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 06b_gold_threads — topic threads: multi-day attention, comebacks, Model B input
# MAGIC
# MAGIC **Why (decision D19).** GDELT links an article to an event only within the event's UTC day (D18), so a story
# MAGIC built from event IDs cannot be followed past midnight. A **topic thread** joins stories with the same
# MAGIC *specific* key on any day: actor pair (either order) + CAMEO root code + location. Example: Iran–US
# MAGIC consultations in Geneva on Jun 15 and again on Jun 22 belong to one thread.
# MAGIC
# MAGIC | Table | Grain | Used for |
# MAGIC | --- | --- | --- |
# MAGIC | `gdelt_gold.story_thread_map` | story → thread | joins |
# MAGIC | `gdelt_gold.thread_daily` | episode × day | daily curves, dashboard |
# MAGIC | `gdelt_gold.thread_episodes` | one row per episode | Q3–Q7: waves, comebacks, time between peaks |
# MAGIC | `gdelt_gold.thread_features` | eligible episode | Model B (forgotten crises), comeback analysis, ai_query |
# MAGIC
# MAGIC **Rules (00_config, D19).** Episode = thread activity with no silence longer than 30 days. Follow 30 days
# MAGIC from the first day. Daily distinct articles. Fade = < 10% of the running peak day for ≥ 2 days. Comeback =
# MAGIC a later day with ≥ 25% of the first-wave peak and ≥ 5 articles. Eligible: ≥ 20 articles and a peak day ≥ 10.
# MAGIC Episodes starting in the first 30 days of coverage may continue a thread from before Jun 15 (unknown), and
# MAGIC episodes with < 30 days of data left are incomplete: neither gets labels.
# MAGIC
# MAGIC Only stories with specific keys enter threads (hash `story_id`s); generic `ev_` stories do not (D5 v3).
# MAGIC
# MAGIC **D23.** Stories are the refined ones from `05b`. Each comeback is checked against the first wave's text
# MAGIC (`thread_comeback_sim`): `same_story` if the TF-IDF cosine ≥ `THREAD_SAME_SIM`, else `recurrence` (a similar
# MAGIC event with the same key). `label_comeback_same` is the label used for Q5, Q7, Q8.

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-11-14", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql import Window

NOTEBOOK = "06b_gold_threads"
EVENTS, ART, GKG = f"{SILVER}.events", f"{SILVER}.story_articles", f"{SILVER}.gkg_docs"
MAP, DAILY, EPIS, TFEAT = (f"{GOLD}.story_thread_map", f"{GOLD}.thread_daily",
                           f"{GOLD}.thread_episodes", f"{GOLD}.thread_features")
CBSIM = f"{GOLD}.thread_comeback_sim"     # D23: is each comeback the same story or a recurrence?
THREAD_CFG = dict(fade_frac=THREAD_FADE_FRAC, fade_min=THREAD_FADE_DAYS, cb_frac=THREAD_CB_FRAC,
                  cb_min=THREAD_CB_MIN, smooth=1)

# COMMAND ----------

# ---------------------------------------------------------------
# 1. Story -> thread (key without the date)
# ---------------------------------------------------------------
started = _utcnow()
ev = events_with_stories().where(~F.col("story_id").startswith("ev_") & ~F.col("is_historical_ref"))   # refined stories (D23)
a1, a2 = F.coalesce("actor1_code", F.lit("")), F.coalesce("actor2_code", F.lit(""))
loc = F.coalesce("action_feature_id", "action_adm1", "action_country")
ev = ev.withColumn("thread_id", F.substring(F.sha2(F.concat_ws(
    "|", F.least(a1, a2), F.greatest(a1, a2), F.coalesce("event_root_code", F.lit("")), F.coalesce(loc, F.lit(""))), 256), 1, 24))

story_map = ev.groupBy("story_id").agg(F.first("thread_id").alias("thread_id"))   # a story's events share the key
story_map.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(MAP)
story_map = spark.table(MAP)

# Name actors by the sorted pair (same order as the key), so IRN->USA and USA->IRN days give "IRN, USA" consistently
first_is_a1 = a1 <= a2
thread_meta = (ev.withColumn("_name_a", F.when(first_is_a1, F.col("actor1_name")).otherwise(F.col("actor2_name")))
                 .withColumn("_name_b", F.when(first_is_a1, F.col("actor2_name")).otherwise(F.col("actor1_name")))
                 .groupBy("thread_id").agg(
    F.mode("_name_a").alias("actor1_name"), F.mode("_name_b").alias("actor2_name"),
    F.mode("event_root_code").alias("event_root_code"), F.mode("action_country").alias("action_country"),
    F.mode("action_geo_fullname").alias("location_name")))

# ---------------------------------------------------------------
# 2. Daily distinct articles per thread, split into episodes
# ---------------------------------------------------------------
art = (spark.table(ART).where(~F.col("left_censored")).join(story_map, "story_id")
       .withColumn("day", F.to_date("mention_ts")))
daily = art.groupBy("thread_id", "day").agg(
    F.countDistinct("url_norm").alias("articles"), F.countDistinct("domain").alias("domains"),
    F.avg("doc_tone").alias("tone_mean"))

w = Window.partitionBy("thread_id").orderBy("day")
daily = (daily.withColumn("_gap", F.datediff("day", F.lag("day").over(w)))
              .withColumn("_new", F.when(F.col("_gap").isNull() | (F.col("_gap") > EPISODE_GAP_DAYS), 1).otherwise(0))
              .withColumn("_ep", F.sum("_new").over(w.rowsBetween(Window.unboundedPreceding, Window.currentRow)))
              .withColumn("episode_id", F.concat_ws("_", "thread_id", F.col("_ep").cast("string")))
              .drop("_gap", "_new", "_ep"))
ep_bounds = daily.groupBy("episode_id").agg(F.min("day").alias("start_day"), F.max("day").alias("last_day"))
daily = daily.join(ep_bounds, "episode_id").withColumn("day_idx", F.datediff("day", "start_day"))
daily.select("thread_id", "episode_id", "day", "day_idx", "articles", "domains", "tone_mean") \
     .write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(DAILY)

# COMMAND ----------

# ---------------------------------------------------------------
# 3. Episode summary + curve labels (daily version of the story curve logic)
# ---------------------------------------------------------------
daily = spark.table(DAILY)
data_end_day = daily.agg(F.max("day")).first()[0]
left_cut = COVERAGE_START + _dt.timedelta(days=EPISODE_GAP_DAYS)

eps = (daily.where(F.col("day_idx") < THREAD_FOLLOW_DAYS).groupBy("thread_id", "episode_id").agg(
          F.sum("articles").alias("articles_30d"), F.max("articles").alias("peak_day_articles"),
          F.count("*").alias("active_days"), (F.max("day_idx") + 1).alias("span_days"))
       .join(ep_bounds, "episode_id")
       .withColumn("observed_days", F.least(F.lit(THREAD_FOLLOW_DAYS),
                                            F.datediff(F.lit(data_end_day), "start_day") + 1))
       .withColumn("fully_observed", F.col("observed_days") >= THREAD_FOLLOW_DAYS)
       .withColumn("left_censored", F.col("start_day") < F.lit(left_cut))
       .withColumn("labelled", F.col("fully_observed") & ~F.col("left_censored"))
       .withColumn("eligible", (F.col("articles_30d") >= THREAD_MIN_ARTICLES)
                               & (F.col("peak_day_articles") >= THREAD_MIN_PEAK_DAY))
       .withColumn("fold_week", F.floor(F.datediff("start_day", F.lit(COVERAGE_START)) / 7).cast("int"))
       .join(thread_meta, "thread_id", "left")
       .withColumn("is_us", F.col("action_country") == "US"))

CURVE_SCHEMA = T.StructType([
    T.StructField("episode_id", T.StringType()),
    T.StructField("peak1_smoothed", T.DoubleType()), T.StructField("peak1_raw", T.IntegerType()),
    T.StructField("peak1_hour", T.IntegerType()), T.StructField("faded", T.BooleanType()),
    T.StructField("fade_start_hour", T.IntegerType()), T.StructField("articles_before_fade", T.IntegerType()),
    T.StructField("comeback", T.BooleanType()), T.StructField("comeback_hour", T.IntegerType()),
    T.StructField("secondary_peak_ratio", T.DoubleType()), T.StructField("time_between_peaks", T.IntegerType()),
    T.StructField("n_waves", T.IntegerType()),
])


def thread_curve_udf(pdf):
    import numpy as np
    import pandas as pd
    n = int(pdf["observed_days"].iloc[0])
    counts = np.zeros(n)
    for d, a in zip(pdf["day_idx"], pdf["articles"]):
        if 0 <= d < n:
            counts[int(d)] = a
    res = analyze_curve(counts, **THREAD_CFG)
    res["episode_id"] = pdf["episode_id"].iloc[0]
    return pd.DataFrame([res])[[f.name for f in CURVE_SCHEMA.fields]]


curves = (daily.join(eps.where("eligible").select("episode_id", "observed_days"), "episode_id")
               .where(F.col("day_idx") < F.col("observed_days"))
               .select("episode_id", "day_idx", "articles", "observed_days")
               .groupBy("episode_id").applyInPandas(thread_curve_udf, schema=CURVE_SCHEMA)
               # the shared function counts "steps"; for threads a step is a day
               .withColumnRenamed("peak1_hour", "peak1_day").withColumnRenamed("fade_start_hour", "fade_start_day")
               .withColumnRenamed("comeback_hour", "comeback_day")
               .withColumnRenamed("time_between_peaks", "days_between_peaks"))
eps.join(curves, "episode_id", "left") \
   .write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(EPIS)

# COMMAND ----------

# ---------------------------------------------------------------
# 3b. Is a comeback the same story? (D23)
# A thread joins stories by coded fields only, so a "comeback" can be an unrelated event with the same key
# (another US-Turkey consultation in Ankara). Compare the TF-IDF vector of the first wave's articles (days
# before the fade) with the comeback wave's (comeback day + 2 days). Needs silver.token_idf from 05b.
# ---------------------------------------------------------------
cb = (spark.table(EPIS).where("eligible AND comeback")
      .select("episode_id", "fade_start_day", "comeback_day"))
cb_art = (art.select("thread_id", "day", "url_norm").distinct()
          .join(spark.table(DAILY).select("thread_id", "episode_id", "day", "day_idx"), ["thread_id", "day"])
          .join(cb, "episode_id")
          .withColumn("wave", F.when(F.col("day_idx") < F.col("fade_start_day"), F.lit("w1"))
                               .when((F.col("day_idx") >= F.col("comeback_day"))
                                     & (F.col("day_idx") <= F.col("comeback_day") + 2), F.lit("w2")))
          .where(F.col("wave").isNotNull()))
names = spark.table(GKG).select("url_norm", "persons", "orgs")
cb_tok = (cb_art.select("url_norm").distinct().join(names, "url_norm", "left")
          .select("url_norm", F.explode(F.array_distinct(F.concat(
              headline_tokens(F.col("url_norm")), entity_tokens(F.col("persons"), F.col("orgs"))))).alias("token")))
vec = tfidf_vectors(cb_art.join(cb_tok, "url_norm").select("episode_id", "wave", "token"),
                    spark.table(f"{SILVER}.token_idf"), ["episode_id", "wave"], top=50)
w1 = vec.where("wave = 'w1'").select("episode_id", "token", F.col("w").alias("wa"))
w2 = vec.where("wave = 'w2'").select("episode_id", "token", F.col("w").alias("wb"))
sim = w1.join(w2, ["episode_id", "token"]).groupBy("episode_id").agg(F.sum(F.col("wa") * F.col("wb")).alias("_sim"))
waves = vec.groupBy("episode_id").agg(F.countDistinct("wave").alias("_waves"))
(cb.select("episode_id").join(waves, "episode_id", "left").join(sim, "episode_id", "left")
   .withColumn("comeback_similarity",
               F.when(F.col("_waves") == 2, F.coalesce("_sim", F.lit(0.0))))      # null = a wave has no text
   .withColumn("comeback_kind", F.when(F.col("comeback_similarity").isNull(), F.lit("unknown"))
                                 .when(F.col("comeback_similarity") >= THREAD_SAME_SIM, F.lit("same_story"))
                                 .otherwise(F.lit("recurrence")))
   .drop("_waves", "_sim")
   .write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(CBSIM))

# COMMAND ----------

# ---------------------------------------------------------------
# 4. thread_features: eligible episodes, features from the first wave only (before the fade day)
# ---------------------------------------------------------------
pop = (spark.table(EPIS).where("eligible")
       .withColumn("cutoff_day", F.when(F.col("faded"), F.col("fade_start_day")).otherwise(F.col("observed_days")))
       .withColumn("days_to_fade", F.coalesce("fade_start_day", "observed_days"))       # censored if never faded
       .withColumn("label_comeback", F.when(F.col("labelled") & F.col("faded"), F.col("comeback").cast("int")))
       .join(spark.table(CBSIM), "episode_id", "left")
       # D23: a comeback counts only if it is the same story; unknown similarity -> no label
       .withColumn("label_comeback_same",
                   F.when(F.col("labelled") & F.col("faded") & ~F.col("comeback"), F.lit(0))
                    .when(F.col("labelled") & F.col("faded") & (F.col("comeback_kind") == "same_story"), F.lit(1))
                    .when(F.col("labelled") & F.col("faded") & (F.col("comeback_kind") == "recurrence"), F.lit(0))))
keys = pop.select("episode_id", "thread_id", "start_day", "cutoff_day")

# events of the episode registered before the cutoff day
types = F.array("actor1_type1", "actor1_type2", "actor2_type1", "actor2_type2")
ev_ep = (ev.join(keys, "thread_id")
           .where((F.to_date("date_added_ts") >= F.col("start_day"))
                  & (F.datediff(F.to_date("date_added_ts"), F.col("start_day")) < F.col("cutoff_day"))))
ev_feats = ev_ep.groupBy("episode_id").agg(
    F.count("*").alias("n_events"),
    F.mode("quad_class").alias("quad_class"),
    F.avg((F.col("quad_class") == 4).cast("double")).alias("quad4_share"),
    F.min("goldstein").alias("goldstein_min"), F.avg("goldstein").alias("goldstein_mean"),
    F.avg("avg_tone").alias("event_tone_mean"),
    *[F.max(F.coalesce(F.array_contains(types, t), F.lit(False)).cast("int")).alias(f"actor_{t.lower()}")
      for t in ACTOR_TYPES])

# first-wave articles and their GKG records
art_ep = (art.join(keys, "thread_id")
             .where((F.col("day") >= F.col("start_day")) & (F.datediff("day", "start_day") < F.col("cutoff_day"))))
wave = art_ep.groupBy("episode_id").agg(
    F.countDistinct("url_norm").alias("w1_articles"), F.countDistinct("domain").alias("w1_domains"),
    F.countDistinct("src_lang").alias("w1_languages"), F.avg("doc_tone").alias("w1_tone_mean"),
    F.min("doc_tone").alias("w1_tone_min"))
gkg = spark.table(GKG).select("url_norm", "themes", "tone_negative", "word_count", "kill_count", "wound_count",
                              "affect_count", "arrest_count", "kidnap_count", "location_countries")
gkg_feats = art_ep.select("episode_id", "url_norm").distinct().join(gkg, "url_norm").groupBy("episode_id").agg(
    F.count("*").alias("gkg_docs"),
    *[F.avg(has_group(p)).alias(f"theme_{g}_share") for g, p in THEME_GROUPS.items()],
    F.avg("tone_negative").alias("gkg_tone_negative"),
    *[F.max(clean_count(t)).alias(f"{t}_max") for t in ("kill", "wound", "affect", "arrest", "kidnap")],   # D22 cap
    F.size(F.array_distinct(F.flatten(F.collect_list("location_countries")))).alias("gkg_countries_mentioned"))

tf = (pop.join(ev_feats, "episode_id", "left").join(wave, "episode_id", "left").join(gkg_feats, "episode_id", "left")
      .withColumn("is_crisis",
                  (F.col("quad_class") == 4) | (F.col("goldstein_min") <= -5)
                  | (F.coalesce("theme_conflict_share", F.lit(0.0)) >= 0.3)
                  | (F.coalesce("theme_disaster_share", F.lit(0.0)) >= 0.3)
                  | (F.coalesce("kill_max", F.lit(0.0)) > 0) | (F.coalesce("affect_max", F.lit(0.0)) > 0)))
tf.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(TFEAT)

# COMMAND ----------

# ---------------------------------------------------------------
# 5. Counts for the report
# ---------------------------------------------------------------
e = spark.table(EPIS).agg(
    F.countDistinct("thread_id").alias("threads"), F.count("*").alias("episodes"),
    F.sum(F.col("eligible").cast("int")).alias("eligible"),
    F.sum((F.col("eligible") & F.col("labelled")).cast("int")).alias("labelled"),
    F.sum((F.col("eligible") & F.col("labelled") & F.col("faded")).cast("int")).alias("faded"),
    F.sum((F.col("eligible") & F.col("labelled") & F.col("comeback")).cast("int")).alias("comebacks"),
    F.sum((F.col("eligible") & F.col("labelled") & F.col("is_us")).cast("int")).alias("us"),
    F.sum((F.col("eligible") & F.col("labelled") & F.col("is_us") & F.col("comeback")).cast("int")).alias("us_cb"),
).first()
c = spark.table(TFEAT).agg(F.sum(F.col("is_crisis").cast("int")).alias("crisis"),
                           F.sum((F.col("is_crisis") & F.col("faded")).cast("int")).alias("crisis_faded")).first()
n_stories = events_with_stories().select("story_id").distinct().count()
n_mapped = spark.table(MAP).count()

record_dq(NOTEBOOK, "gold", "T-MAP", "Stories in a topic thread (specific key)", n_stories, n_mapped, "map")
record_dq(NOTEBOOK, "gold", "T-ELIG", "Episodes eligible (>= 20 articles, peak day >= 10)", e.episodes, e.eligible, "select")
record_dq(NOTEBOOK, "gold", "T-LAB", "Eligible episodes with labels (not left-censored, 30 days observed)", e.eligible, e.labelled, "select")
record_dq(NOTEBOOK, "gold", "T-FADE", "Labelled eligible episodes that faded", e.labelled, e.faded, "label")
record_dq(NOTEBOOK, "gold", "T-CB", "Faded episodes that came back", e.faded, e.comebacks, "label")
k = {r.comeback_kind: r["count"] for r in spark.table(CBSIM).join(spark.table(EPIS).where("labelled"), "episode_id")
                                          .groupBy("comeback_kind").count().collect()}
record_dq(NOTEBOOK, "gold", "T-CBSAME", f"Labelled comebacks that are the same story (cosine >= {THREAD_SAME_SIM})",
          e.comebacks, k.get("same_story", 0), "label")
log_runs([{"notebook": NOTEBOOK, "dataset": "gold", "day": None, "status": "SUCCESS", "started_at": started,
           "rows_written": e.episodes, "message": f"data_end_day={data_end_day}"}])

display(spark.createDataFrame([
    ("Stories in threads / all stories", f"{n_mapped:,} / {n_stories:,}"),
    ("Threads / episodes", f"{e.threads:,} / {e.episodes:,}"),
    ("Eligible episodes", f"{e.eligible:,}"),
    (f"Eligible + labelled (start {left_cut}..{data_end_day - _dt.timedelta(days=THREAD_FOLLOW_DAYS - 1)})", f"{e.labelled:,}"),
    ("... faded within 30 days", f"{e.faded:,} ({100 * e.faded / max(e.labelled, 1):.1f}%)"),
    ("... of faded, came back", f"{e.comebacks:,} ({100 * e.comebacks / max(e.faded, 1):.1f}% = comeback base rate)"),
    ("US labelled episodes / US comebacks (Q5, Q7)", f"{e.us:,} / {e.us_cb:,}"),
    ("... comebacks: same story / recurrence / no text (D23)",
     f"{k.get('same_story', 0):,} / {k.get('recurrence', 0):,} / {k.get('unknown', 0):,}"),
    ("Crisis episodes (Model B) / of which faded", f"{c.crisis:,} / {c.crisis_faded:,}"),
], "metric string, value string"))

# COMMAND ----------

# MAGIC %md ## Sanity checks: biggest comeback episodes, and the time between peaks

# COMMAND ----------

display(spark.table(EPIS).where("eligible AND labelled AND comeback").join(spark.table(CBSIM), "episode_id", "left")
        .select("episode_id", "comeback_kind", "comeback_similarity", "actor1_name", "actor2_name", "event_root_code", "location_name", "start_day",
                "articles_30d", "peak1_day", "fade_start_day", "comeback_day", "days_between_peaks",
                "secondary_peak_ratio", "n_waves")
        .orderBy(F.desc("articles_30d")).limit(20))
display(spark.table(EPIS).where("eligible AND labelled AND comeback").join(spark.table(CBSIM), "episode_id", "left")
        .groupBy("days_between_peaks").pivot("comeback_kind").count().orderBy("days_between_peaks"))
display(spark.table(CBSIM).withColumn("bucket", F.format_number(F.floor(F.col("comeback_similarity") * 10) / 10, 1))
        .groupBy("bucket").count().orderBy("bucket"))