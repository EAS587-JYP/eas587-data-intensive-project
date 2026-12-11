# Databricks notebook source
# MAGIC %md
# MAGIC # 07_gold_story_features — ML tables for both models
# MAGIC
# MAGIC Every feature uses only information from **before a cutoff hour**, so nothing leaks from the period a model
# MAGIC predicts. One shared function (`build_features`) computes the same features for both tables:
# MAGIC
# MAGIC | Table | Model | Population | Cutoff | Label |
# MAGIC | --- | --- | --- | --- | --- |
# MAGIC | `gdelt_gold.story_features_early` | A: sustained vs flash (within the UTC day) | starts 01:00–11:59 UTC, ≥ 5 articles in hours 0–2, ≥ 2 in the busiest of those hours | hour 3 | `label_sustained` = ≥ 3 articles in hours 6–11 |
# MAGIC | `gdelt_gold.story_features` | B: forgotten crises (survival) | eligible stories with a real first wave | fade hour, else observed hours | `hours_to_fade`, `faded` |
# MAGIC
# MAGIC Why Model A changed (decision D16): GDELT links articles to an event for about a day; later coverage of the
# MAGIC same topic gets new event IDs. On the slice only 2 of 18,426 faded stories "came back" and only ~0.1% had
# MAGIC coverage on days 1-5, so multi-day labels are not learnable at event level. Model A therefore predicts within
# MAGIC the UTC day (D16b, D18): GDELT links >99.5% of mentions within the event's UTC calendar day, so the label
# MAGIC window must end before midnight for every story. Multi-day attention, comebacks and Model B move to topic threads.
# MAGIC All thresholds live in `00_config` (EARLY_*, SUSTAIN_*).
# MAGIC
# MAGIC | Feature group | Features |
# MAGIC | --- | --- |
# MAGIC | Event (CAMEO) | root code, QuadClass, Goldstein min/mean, event tone, actor-type flags, action country, n events |
# MAGIC | Early coverage | articles, domains, languages, translated share, articles per early hour, tone, sentences, confidence |
# MAGIC | GKG | theme-group shares, tone components, word count, casualty counts, countries mentioned, syndicated share |
# MAGIC | Timing | start hour (UTC), local start hour at the event location (from longitude), day of week, fold_week |
# MAGIC | Outlet origin | share of early articles from non-US country-code domains, number of such countries (approximate: .com is unknown-origin) |

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-06-28", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import functions as F

NOTEBOOK = "07_gold_story_features"
SUMMARY, FEATURES, EARLY = f"{GOLD}.story_summary", f"{GOLD}.story_features", f"{GOLD}.story_features_early"
ART, GKG, EVENTS = f"{SILVER}.story_articles", f"{SILVER}.gkg_docs", f"{SILVER}.events"

# THEME_GROUPS, ACTOR_TYPES, GENERIC_CCTLDS and has_group() live in 00_config (shared with 06b_gold_threads).

# COMMAND ----------

# ---------------------------------------------------------------
# Shared feature builder: pop needs story_id, t0, cutoff_hour. Only data before t0 + cutoff_hour is used.
# ---------------------------------------------------------------
def articles_with_hour(story_ids_t0):
    return (spark.table(ART).join(story_ids_t0, "story_id")
            .withColumn("hour_idx", F.greatest(F.lit(0), F.floor(
                (F.unix_timestamp("mention_ts") - F.unix_timestamp("t0")) / 3600)).cast("int")))


def build_features(pop):
    keys = pop.select("story_id", "t0", "cutoff_hour")
    art = (articles_with_hour(keys).where(F.col("hour_idx") < F.col("cutoff_hour"))
           .withColumn("_tld", F.regexp_extract("domain", r"\.([a-z]+)$", 1))
           .withColumn("_foreign_cctld", (F.length("_tld") == 2) & (F.col("_tld") != "us")
                                         & ~F.col("_tld").isin(*GENERIC_CCTLDS)))

    wave = art.groupBy("story_id").agg(
        F.count("*").alias("w1_articles"),
        F.countDistinct("domain").alias("w1_domains"),
        F.countDistinct("src_lang").alias("w1_languages"),
        F.avg(F.col("is_translated").cast("double")).alias("w1_translated_share"),
        F.sum((F.col("hour_idx") < 2).cast("int")).alias("w1_articles_first_2h"),
        *[F.sum((F.col("hour_idx") == h).cast("int")).alias(f"w1_h{h}") for h in range(EARLY_HOURS)],
        F.avg("doc_tone").alias("w1_tone_mean"),
        F.min("doc_tone").alias("w1_tone_min"),
        F.avg("n_sentences").alias("w1_sentences_mean"),
        F.avg("max_confidence").alias("w1_confidence_mean"),
        F.avg("doc_len").alias("w1_doc_len_mean"),
        # Outlet origin (approximate): share of early articles from non-US country-code domains (.uk, .in, .de ...)
        F.avg(F.col("_foreign_cctld").cast("double")).alias("w1_foreign_cctld_share"),
        F.countDistinct(F.when(F.col("_foreign_cctld"), F.col("_tld"))).alias("w1_cctld_countries"),
    )

    gkg = spark.table(GKG).select("url_norm", "themes", "tone", "tone_positive", "tone_negative", "tone_polarity",
                                  "activity_density", "word_count", "kill_count", "wound_count", "affect_count",
                                  "arrest_count", "kidnap_count", "location_countries", "is_syndicated")
    gkg_feats = art.select("story_id", "url_norm").join(gkg, "url_norm").groupBy("story_id").agg(
        F.count("*").alias("gkg_docs"),
        *[F.avg(has_group(p)).alias(f"theme_{g}_share") for g, p in THEME_GROUPS.items()],
        F.avg(F.size("themes")).alias("gkg_themes_per_doc"),
        F.avg("tone").alias("gkg_tone_mean"),
        F.avg("tone_positive").alias("gkg_tone_positive"),
        F.avg("tone_negative").alias("gkg_tone_negative"),
        F.avg("tone_polarity").alias("gkg_polarity"),
        F.avg("activity_density").alias("gkg_activity_density"),
        F.avg("word_count").alias("gkg_word_count"),
        *[F.max(clean_count(t)).alias(f"{t}_max") for t in ("kill", "wound", "affect", "arrest", "kidnap")],   # D22 cap
        F.size(F.array_distinct(F.flatten(F.collect_list("location_countries")))).alias("gkg_countries_mentioned"),
        F.avg(F.col("is_syndicated").cast("double")).alias("gkg_syndicated_share"),
    )

    types = F.array("actor1_type1", "actor1_type2", "actor2_type1", "actor2_type2")
    ev = (events_with_stories().join(keys, "story_id")
          .where(F.unix_timestamp("date_added_ts") < F.unix_timestamp("t0") + F.col("cutoff_hour") * 3600))
    ev_feats = ev.groupBy("story_id").agg(
        F.count("*").alias("n_events"),
        F.mode("event_root_code").alias("event_root_code"),
        F.mode("quad_class").alias("quad_class"),
        F.mode("action_country").alias("action_country"),
        F.min("goldstein").alias("goldstein_min"),
        F.avg("goldstein").alias("goldstein_mean"),
        F.avg("avg_tone").alias("event_tone_mean"),
        F.max("is_root_event").alias("is_root_event"),
        F.avg(F.col("action_geo_type").isin(3, 4).cast("double")).alias("city_level_share"),
        F.avg("action_long").alias("event_long"),
        *[F.max(F.coalesce(F.array_contains(types, t), F.lit(False)).cast("int")).alias(f"actor_{t.lower()}")
          for t in ACTOR_TYPES],
    )
    return (pop.join(wave, "story_id", "left").join(gkg_feats, "story_id", "left").join(ev_feats, "story_id", "left")
               .withColumn("w1_speed_share_2h", F.col("w1_articles_first_2h") / F.col("w1_articles"))
               # local solar hour where the event happened: UTC hour + longitude / 15 (no time-zone table needed)
               .withColumn("local_start_hour", F.pmod((F.col("start_hour_utc") + F.round(F.col("event_long") / 15)).cast("int"), F.lit(24)))
               .withColumn("early_peak", F.greatest(*[F.coalesce(f"w1_h{h}", F.lit(0)) for h in range(EARLY_HOURS)]))
               .withColumn("is_crisis",
                           (F.col("quad_class") == 4) | (F.col("goldstein_min") <= -5)
                           | (F.coalesce("theme_conflict_share", F.lit(0.0)) >= 0.3)
                           | (F.coalesce("theme_disaster_share", F.lit(0.0)) >= 0.3)
                           | (F.coalesce("kill_max", F.lit(0.0)) > 0) | (F.coalesce("affect_max", F.lit(0.0)) > 0))
               .withColumn("is_us", F.col("action_country") == "US"))   # FIPS code for the United States

# COMMAND ----------

# ---------------------------------------------------------------
# Model A table: sustained vs flash within the news day, predicted at hour EARLY_HOURS
# ---------------------------------------------------------------
started = _utcnow()
summary = spark.table(SUMMARY).where(F.col("observed_hours") >= EARLY_HOURS)
keys = summary.select("story_id", "t0")
counts = (articles_with_hour(keys).groupBy("story_id").agg(
    F.sum((F.col("hour_idx") < EARLY_HOURS).cast("int")).alias("early_articles"),
    F.max(F.when(F.col("hour_idx") < EARLY_HOURS, 1)).alias("_has_early"),
    F.sum(F.col("hour_idx").between(SUSTAIN_FROM_HOUR, SUSTAIN_TO_HOUR - 1).cast("int")).alias("later_articles")))
hourly_early = (spark.table(f"{GOLD}.story_hourly").where(F.col("hour_idx") < EARLY_HOURS)
                .groupBy("story_id").agg(F.max("articles").alias("early_peak_hour_articles")))
pop_a = (summary.join(counts, "story_id").join(hourly_early, "story_id")
         .where((F.col("early_articles") >= EARLY_MIN_ARTICLES) & (F.col("early_peak_hour_articles") >= EARLY_MIN_PEAK))
         # label window must end before UTC midnight (GDELT links mentions within the event's UTC day only)
         .where(F.col("start_hour_utc").between(START_HOUR_MIN, START_HOUR_MAX))
         .withColumn("cutoff_hour", F.lit(EARLY_HOURS))
         .withColumn("label_observed", F.col("observed_hours") >= SUSTAIN_TO_HOUR)
         # label only when the whole label window is observed; younger stories are scored live
         .withColumn("label_sustained", F.when(F.col("label_observed"),
                                               (F.col("later_articles") >= SUSTAIN_MIN_ARTICLES).cast("int")))
         .withColumn("is_live", ~F.col("label_observed"))
         .select("story_id", "t0", "cutoff_hour", "label_sustained", "is_live", "later_articles", "articles_7d",
                 "lifespan_hours", "start_date", "start_hour_utc", "start_dow", "fold_week"))
build_features(pop_a).write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(EARLY)

# COMMAND ----------

# ---------------------------------------------------------------
# Model B table: survival (time to fade) for eligible stories with a real first wave
# ---------------------------------------------------------------
# A faded story must have had a real first wave (>= ELIGIBLE_MIN_PEAK articles in its peak hour before the fade).
# Otherwise one stray early article sets t0 and the real coverage later distorts the time to fade.
all_eligible = spark.table(SUMMARY).where("eligible")
pop_b = (all_eligible.where(~F.col("faded") | (F.col("peak1_raw") >= ELIGIBLE_MIN_PEAK))
         .withColumn("cutoff_hour", F.when(F.col("faded"), F.col("fade_start_hour")).otherwise(F.col("observed_hours")))
         .withColumn("hours_to_fade", F.coalesce("fade_start_hour", "observed_hours"))   # censored if never faded
         .select("story_id", "t0", "cutoff_hour", "faded", "fade_start_hour", "hours_to_fade", "observed_hours",
                 "fully_observed", "peak1_raw", "peak1_hour", "articles_7d", "domains_7d", "lifespan_hours",
                 "lifespan_class", "start_date", "start_hour_utc", "start_dow", "fold_week"))
build_features(pop_b).write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(FEATURES)

# COMMAND ----------

# ---------------------------------------------------------------
# Summary for the report
# ---------------------------------------------------------------
a = spark.table(EARLY).agg(
    F.count("*").alias("rows"),
    F.sum(F.col("label_sustained").isNotNull().cast("int")).alias("labelled"),
    F.sum(F.coalesce("label_sustained", F.lit(0))).alias("sustained"),
    F.sum(F.col("is_live").cast("int")).alias("live"),
    F.countDistinct(F.when(F.col("label_sustained").isNotNull(), F.col("fold_week"))).alias("weeks"),
    F.avg(F.col("gkg_docs").isNull().cast("double")).alias("no_gkg")).first()
b = spark.table(FEATURES).agg(
    F.count("*").alias("rows"), F.sum(F.col("faded").cast("int")).alias("faded"),
    F.sum(F.col("is_crisis").cast("int")).alias("crisis"),
    F.sum((F.col("is_crisis") & F.col("faded")).cast("int")).alias("crisis_faded")).first()
n_elig = all_eligible.count()

A_POP = (f"start {START_HOUR_MIN:02d}:00-{START_HOUR_MAX:02d}:59 UTC, "
         f">= {EARLY_MIN_ARTICLES} articles in hours 0-{EARLY_HOURS - 1}")
A_LAB = f">= {SUSTAIN_MIN_ARTICLES} articles in hours {SUSTAIN_FROM_HOUR}-{SUSTAIN_TO_HOUR - 1}"
record_dq(NOTEBOOK, "gold", "A-ROWS", f"Model A: stories with {A_POP}", a.rows, a.rows, "select")
record_dq(NOTEBOOK, "gold", "A-POS", f"Model A: labelled stories that were sustained ({A_LAB})", a.labelled, a.sustained, "label")
record_dq(NOTEBOOK, "gold", "F-WAVE1", "Model B: eligible stories dropped, first wave too small (stray early article)", n_elig, n_elig - b.rows, "drop")
record_dq(NOTEBOOK, "gold", "B-ROWS", "Model B: crisis stories (survival population)", b.rows, b.crisis, "select")
log_runs([{"notebook": NOTEBOOK, "dataset": "gold", "day": None, "status": "SUCCESS", "started_at": started,
           "rows_written": a.rows + b.rows, "message": "story_features_early + story_features"}])

display(spark.createDataFrame([
    (f"Model A rows ({A_POP})", f"{a.rows:,}"),
    ("Model A labelled (label window fully observed)", f"{a.labelled:,}"),
    (f"Model A positives: sustained ({A_LAB})", f"{a.sustained:,} ({100 * a.sustained / max(a.labelled, 1):.2f}% = base rate)"),
    ("Model A live stories to score", f"{a.live:,}"),
    ("Model A labelled weekly folds", f"{a.weeks}"),
    ("Model A rows without GKG data", f"{100 * (a.no_gkg or 0):.1f}%"),
    ("Model B rows (eligible, real first wave)", f"{b.rows:,}"),
    ("Model B crisis stories / of which faded", f"{b.crisis:,} / {b.crisis_faded:,}"),
    ("F-WAVE1 dropped (stray first wave)", f"{n_elig - b.rows:,} of {n_elig:,}"),
], "metric string, value string"))

# COMMAND ----------

# MAGIC %md ## Sanity check: sustained rate by root code (Model A)

# COMMAND ----------

display(spark.table(EARLY).where("label_sustained IS NOT NULL").groupBy("event_root_code")
        .agg(F.count("*").alias("stories"), F.round(100 * F.avg("label_sustained"), 2).alias("sustained_pct"))
        .orderBy(F.desc("stories")))
