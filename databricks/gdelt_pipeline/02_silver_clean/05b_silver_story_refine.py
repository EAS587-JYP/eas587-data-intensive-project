# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 05b_silver_story_refine — split over-merged stories using the articles' text (D23)
# MAGIC
# MAGIC **Problem (audit C9).** `02_silver_events` groups events by day + actor pair + CAMEO root code + place (E4).
# MAGIC Those coded fields cannot tell topics apart: "Canada + media + Toronto + consult" fits a documentary, a gold
# MAGIC heist and gas prices alike. Only 6 of 17 sampled multi-article stories were one happening.
# MAGIC
# MAGIC **Fix.** Inside each key group (the old story), two events stay together only if
# MAGIC 1. **an article reports both** (GDELT coded both from the same text), or
# MAGIC 2. **their articles' headlines are similar**: TF-IDF cosine ≥ `STORY_SIM_MIN` (0.30, calibrated by `11_ai_query`).
# MAGIC
# MAGIC Events are then clustered with **average linkage** (D26): a group of events joins a story only if its
# MAGIC average score with the story's events is ≥ the threshold (shared article = 0.6, else cosine). Plain
# MAGIC "any one link" clustering chained unrelated events (13_story_purity: 57% of mixed pairs had no direct link). Text = headline words in the URL slug + GKG persons/organisations.
# MAGIC TF-IDF gives rare, specific words ("talarico", "ceuta") high weight and common ones ("trump", "says") low
# MAGIC weight, so two articles only look alike when they share what makes a story specific.
# MAGIC
# MAGIC | Output | Grain | Notes |
# MAGIC | --- | --- | --- |
# MAGIC | `gdelt_silver.token_idf` | token | document frequency on a 20% article sample, `idf = ln((N+1)/(df+1)) + 1` |
# MAGIC | `gdelt_silver.story_pair_sims` | event pair inside a key group | cosine + shared-article flag (input for calibration) |
# MAGIC | `gdelt_silver.story_map_refined` | event | `story_key` (old) → `story_id` (new); only key groups with ≥ 2 events |
# MAGIC | `gdelt_silver.story_articles` | story × article | rebuilt with the refined stories (same schema as 03) |
# MAGIC
# MAGIC **Order:** after 02–04, before 06. Re-run after any re-run of 02 or 03 (03 rewrites `story_articles`).
# MAGIC Downstream notebooks read events through `events_with_stories()` (00_config), which applies the refined map.
# MAGIC
# MAGIC **Re-cluster only.** `recompute = auto` (default) computes tokens, IDF and pair similarities the first time and
# MAGIC reuses them afterwards (unless `force_rerun`). After calibration, put the new `STORY_SIM_MIN` in `00_config` and
# MAGIC run again: only the clustering and `story_articles` are rebuilt from `story_pair_sims`.

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-11-14", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")
dbutils.widgets.dropdown("recompute", "auto", ["auto", "true", "false"], "Recompute tokens, IDF and pair similarities")
dbutils.widgets.text("sim_min", "", "Similarity threshold (blank = STORY_SIM_MIN from 00_config)")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import types as T

NOTEBOOK = "05b_silver_story_refine"
EVENTS, MENT, GKG, ART = f"{SILVER}.events", f"{SILVER}.mentions", f"{SILVER}.gkg_docs", f"{SILVER}.story_articles"
IDF, PAIRS, REFINED = f"{SILVER}.token_idf", f"{SILVER}.story_pair_sims", f"{SILVER}.story_map_refined"
_rc = dbutils.widgets.get("recompute")
# auto: compute the first time (or with force_rerun); afterwards reuse story_pair_sims and only re-cluster
RECOMPUTE = _rc == "true" or (_rc == "auto" and (FORCE_RERUN or not spark.catalog.tableExists(f"{SILVER}.story_pair_sims")))
_sim = dbutils.widgets.get("sim_min").strip()
SIM_MIN = float(_sim) if _sim else STORY_SIM_MIN
SEED = 42
started = _utcnow()
print(f"recompute={RECOMPUTE}, sim_min={SIM_MIN}")

# Key groups worth refining: key-level stories (not ev_) with at least 2 events
key_events = (spark.table(EVENTS).where(~F.col("story_id").startswith("ev_"))
              .select("global_event_id", F.col("story_id").alias("story_key")))
key_events = (key_events.join(key_events.groupBy("story_key").count().where(F.col("count") >= 2).select("story_key"), "story_key")
              .select("story_key", "global_event_id"))


def article_tokens(urls):
    """(url_norm) -> (url_norm, token): headline words + GKG persons/orgs."""
    names = spark.table(GKG).select("url_norm", "persons", "orgs")
    return (urls.join(names, "url_norm", "left")
                .select("url_norm", F.explode(F.array_distinct(F.concat(
                    headline_tokens(F.col("url_norm")), entity_tokens(F.col("persons"), F.col("orgs"))))).alias("token")))

# COMMAND ----------

# ---------------------------------------------------------------
# 1. IDF on a sample of all articles
# ---------------------------------------------------------------
if RECOMPUTE:
    sample = spark.table(ART).select("url_norm").distinct().sample(fraction=IDF_SAMPLE, seed=SEED)
    n_docs = sample.count()
    df = article_tokens(sample).groupBy("token").agg(F.countDistinct("url_norm").alias("df"))
    idf = (df.where("df >= 2")       # tokens seen once get the maximum idf at use time (tfidf_vectors)
             .withColumn("idf", F.log((F.lit(n_docs) + 1) / (F.col("df") + 1)) + 1))
    idf.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(IDF)
    t = spark.table(IDF).agg(F.count("*").alias("tokens"), F.min("idf").alias("lo"), F.max("idf").alias("hi")).first()
    print(f"IDF from {n_docs:,} sampled articles: {t.tokens:,} tokens (idf {t.lo:.2f} .. {t.hi:.2f})")
    display(spark.table(IDF).orderBy("idf").limit(30))     # most common tokens = least informative

# COMMAND ----------

# ---------------------------------------------------------------
# 2. Event vectors and 3. pair similarities inside each key group
# ---------------------------------------------------------------
if RECOMPUTE:
    ev_art = (spark.table(MENT).select("global_event_id", "url_norm").distinct()
              .join(key_events, "global_event_id"))
    tok = article_tokens(ev_art.select("url_norm").distinct())
    vec = tfidf_vectors(ev_art.join(tok, "url_norm").select("story_key", "global_event_id", "token"),
                        spark.table(IDF), ["story_key", "global_event_id"], top=EVENT_TOP_TOKENS)

    a = vec.select("story_key", "token", F.col("global_event_id").alias("e1"), F.col("w").alias("w1"))
    b = vec.select("story_key", "token", F.col("global_event_id").alias("e2"), F.col("w").alias("w2"))
    cos = (a.join(b, ["story_key", "token"]).where(F.col("e1") < F.col("e2"))
            .groupBy("story_key", "e1", "e2").agg(F.sum(F.col("w1") * F.col("w2")).alias("cosine")))

    sa = ev_art.select("story_key", "url_norm", F.col("global_event_id").alias("e1"))
    sb = ev_art.select("story_key", "url_norm", F.col("global_event_id").alias("e2"))
    shared = (sa.join(sb, ["story_key", "url_norm"]).where(F.col("e1") < F.col("e2"))
                .groupBy("story_key", "e1", "e2").agg(F.count("*").alias("shared_articles")))

    has_vec = vec.select(F.col("global_event_id").alias("_e")).distinct()
    pairs = (cos.join(shared, ["story_key", "e1", "e2"], "full")
                .withColumn("cosine", F.coalesce("cosine", F.lit(0.0)))
                .withColumn("shared_articles", F.coalesce("shared_articles", F.lit(0)).cast("int")))
    pairs.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(PAIRS)

    no_text = (key_events.join(has_vec.withColumnRenamed("_e", "global_event_id"), "global_event_id", "left_anti").count())
    n_key_events = key_events.count()
    record_dq(NOTEBOOK, "events", "R0", "Events in multi-event key groups with no headline/name tokens (link by shared article only)",
              n_key_events, no_text, "flag")

# COMMAND ----------

# ---------------------------------------------------------------
# 4. Connected components inside each key group
# ---------------------------------------------------------------
# Pair score: cosine, or SHARED_ARTICLE_SCORE if the pair shares an article and the cosine is lower (D26)
edges = (spark.table(PAIRS)
         .withColumn("score", F.greatest(F.least(F.col("cosine"), F.lit(1.0)),
                                         F.when(F.col("shared_articles") > 0, F.lit(SHARED_ARTICLE_SCORE)).otherwise(F.lit(0.0))))
         .where(F.col("score") > 0).select("story_key", "e1", "e2", "score"))
nodes = key_events.select("story_key", F.col("global_event_id").alias("e1"), F.lit(None).cast("long").alias("e2"),
                          F.lit(None).cast("double").alias("score"))

OUT_SCHEMA = T.StructType([T.StructField("story_key", T.StringType()), T.StructField("global_event_id", T.LongType()),
                           T.StructField("story_id", T.StringType()), T.StructField("events_in_key", T.IntegerType()),
                           T.StructField("events_in_story", T.IntegerType())])
_LINK, _SHARED, _MAXN = STORY_LINKAGE, SHARED_ARTICLE_SCORE, AVG_LINKAGE_MAX_EVENTS


def components(pdf):
    """Cluster the events of one key group. average: agglomerative average linkage on 1 - score, cut where the
    average score between two clusters drops below SIM_MIN (stops chains A~B~C with A, C unrelated).
    single: connected components of pairs with score >= SIM_MIN."""
    import numpy as np
    import pandas as pd
    key = pdf["story_key"].iloc[0]
    nodes_ = sorted(set(pd.concat([pdf["e1"], pdf["e2"]]).dropna().astype("int64").tolist()))
    idx = {e: i for i, e in enumerate(nodes_)}
    n = len(nodes_)
    ed = pdf.dropna(subset=["e2"])
    labels = np.arange(n)
    if n > 1:
        if _LINK == "average" and n <= _MAXN:
            from scipy.cluster.hierarchy import linkage, fcluster
            from scipy.spatial.distance import squareform
            S = np.zeros((n, n))
            for e1, e2, sc in ed[["e1", "e2", "score"]].itertuples(index=False):
                i, j = idx[int(e1)], idx[int(e2)]
                S[i, j] = S[j, i] = max(S[i, j], float(sc))
            D = np.clip(1.0 - S, 0.0, 1.0)
            np.fill_diagonal(D, 0.0)
            labels = fcluster(linkage(squareform(D, checks=False), method="average"),
                              t=1.0 - SIM_MIN + 1e-9, criterion="distance")
        else:
            cut = SIM_MIN if _LINK == "single" else max(SIM_MIN, _SHARED)
            parent = list(range(n))

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x
            for e1, e2, sc in ed[["e1", "e2", "score"]].itertuples(index=False):
                if sc >= cut:
                    r1, r2 = find(idx[int(e1)]), find(idx[int(e2)])
                    if r1 != r2:
                        parent[max(r1, r2)] = min(r1, r2)
            labels = np.array([find(i) for i in range(n)])
    groups = {}
    for e, lab in zip(nodes_, labels):
        groups.setdefault(int(lab), []).append(e)
    comps = sorted(groups.values(), key=min)              # stable numbering: by smallest event id
    rows = []
    for k, members in enumerate(comps, start=1):
        sid = key if len(comps) == 1 else f"{key}_{k}"     # unsplit groups keep their old id
        rows += [(key, e, sid, n, len(members)) for e in members]
    return pd.DataFrame(rows, columns=[f.name for f in OUT_SCHEMA.fields])


refined = nodes.unionByName(edges).groupBy("story_key").applyInPandas(components, schema=OUT_SCHEMA)
refined.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(REFINED)

# COMMAND ----------

# ---------------------------------------------------------------
# 5. Rebuild story_articles with the refined stories
# ---------------------------------------------------------------
rmap = spark.table(REFINED).select("global_event_id", F.col("story_id").alias("_sid"))
mentions = (spark.table(MENT).join(rmap, "global_event_id", "left")
            .withColumn("story_id", F.coalesce("_sid", "story_id")).drop("_sid"))
build_story_articles(mentions).write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(ART)

# COMMAND ----------

# ---------------------------------------------------------------
# 6. Counts for the report
# ---------------------------------------------------------------
r = spark.table(REFINED).agg(
    F.count("*").alias("events"), F.countDistinct("story_key").alias("keys"),
    F.countDistinct("story_id").alias("stories"),
    F.countDistinct(F.when(F.col("story_id") != F.col("story_key"), F.col("story_key"))).alias("split_keys"),
    F.sum((F.col("events_in_story") == 1).cast("int")).alias("singletons")).first()
p = spark.table(PAIRS).agg(F.count("*").alias("pairs"),
                           F.sum(((F.col("shared_articles") > 0) | (F.col("cosine") >= SIM_MIN)).cast("int")).alias("linked")).first()
art_stats = spark.table(ART).agg(F.count("*").alias("rows"), F.countDistinct("story_id").alias("stories")).first()

record_dq(NOTEBOOK, "events", "R1", f"Multi-event key groups split into several stories (sim_min={SIM_MIN}, {STORY_LINKAGE} linkage)", r.keys, r.split_keys, "split")
record_dq(NOTEBOOK, "events", "R2", "Event pairs in the same key group that are linked (shared article or similar headlines)", p.pairs, p.linked, "link")
record_dq(NOTEBOOK, "events", "R3", "Events in multi-event key groups that end up alone", r.events, r.singletons, "own story")
log_runs([{"notebook": NOTEBOOK, "dataset": "events", "day": None, "status": "SUCCESS", "started_at": started,
           "rows_written": r.events, "message": f"sim_min={SIM_MIN}, linkage={STORY_LINKAGE}, recompute={RECOMPUTE}"}])

display(spark.createDataFrame([
    ("Similarity threshold / linkage", f"{SIM_MIN} / {STORY_LINKAGE}"),
    ("Multi-event key groups (old stories)", f"{r.keys:,}"),
    ("... split into more than one story", f"{r.split_keys:,} ({100 * r.split_keys / max(r.keys, 1):.1f}%)"),
    ("Stories from those groups after refinement", f"{r.stories:,}"),
    ("Event pairs compared / linked", f"{p.pairs:,} / {p.linked:,}"),
    ("story_articles rows / stories (all)", f"{art_stats.rows:,} / {art_stats.stories:,}"),
], "metric string, value string"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sanity checks
# MAGIC 1. Cosine distribution of compared pairs (where does the threshold cut?).
# MAGIC 2. Ten random split groups: each new story with up to three headlines. Each new story should read as one
# MAGIC    happening, and different new stories from the same group should be different happenings.

# COMMAND ----------

display(spark.table(PAIRS).withColumn("bucket", F.when(F.col("shared_articles") > 0, "shared article")
                                      .otherwise(F.format_number(F.floor(F.col("cosine") * 10) / 10, 1)))
        .groupBy("bucket").count().orderBy("bucket"))

split_keys = (spark.table(REFINED).where(F.col("story_id") != F.col("story_key")).select("story_key").distinct()
              .orderBy(F.rand(SEED)).limit(10))
display(spark.table(REFINED).join(split_keys, "story_key")
        .join(spark.table(EVENTS).select("global_event_id", "source_url"), "global_event_id")
        .groupBy("story_key", "story_id").agg(F.count("*").alias("events"),
                                                F.slice(F.collect_set("source_url"), 1, 3).alias("headlines"))
        .orderBy("story_key", "story_id"))