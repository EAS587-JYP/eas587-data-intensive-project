# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 12_assumption_checks — evidence for (or against) the pipeline's assumptions
# MAGIC
# MAGIC Read-only, cheap (5% GKG sample, one day of raw mentions, small Gold tables). Each check states the
# MAGIC assumption, the evidence, and a verdict. The summary table at the end goes into the report's validation section.
# MAGIC
# MAGIC | Check | Assumption |
# MAGIC | --- | --- |
# MAGIC | C1 | Excluded GKG themes (ICE, EROSION, DISASTER_FIRE, MANMADE_DISASTER_IMPLIED) are mostly noise — judged from headline words in their URLs |
# MAGIC | C2 | Theme word-forms (EARTHQUAKE / EARTHQUAKES, FLOOD / FLOODS / FLOODING) are the same concept |
# MAGIC | C3 | URL normalisation merges only true duplicates |
# MAGIC | C4 | Stories starting 00:xx UTC are often continuations of the previous day |
# MAGIC | C5 | Same tone + themes on the same day = syndicated copies of one text |
# MAGIC | C6 | The 30-day "historical reference" cut-off (E5) separates old events from current ones |
# MAGIC | C7 | Theme groups other than disaster are not dominated by noisy themes |
# MAGIC | C8 | Casualty counts are parsed correctly from V2Counts |
# MAGIC | C9 | Multi-event stories contain one happening (random sample) |

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-11-14", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import Window

SEED = 42
GKG_SAMPLE = 0.05
AUDIT_DAY = "2026-08-04"           # one ordinary weekday of raw mentions for the URL check
results = []                       # (check, assumption, metric, value, verdict)


def note(check, assumption, metric, value, verdict):
    results.append((check, assumption, metric, str(value), verdict))
    print(f"[{check}] {metric}: {value} -> {verdict}")


gkg = (spark.table(f"{SILVER}.gkg_docs").select("url", "url_norm", "themes", "kill_count", "affect_count",
                                                "content_fp", "is_syndicated", "doc_ts", "source_name")
       .sample(fraction=GKG_SAMPLE, seed=SEED)
       .withColumn("slug", F.lower(F.col("url"))))

# COMMAND ----------

# MAGIC %md ## C1 — What are the excluded themes really about? (headline words in the URL)

# COMMAND ----------

# theme: (regex for the intended meaning, regex for the suspected noise)
C1 = {
    "NATURAL_DISASTER_ICE": (r"snow|winter|storm|freez|icy|blizzard|frost|glacier|ice-sheet|sea-ice|hail",
                             r"immigra|deport|migrant|detain|detention|ice-agent|ice-raid|ice-officer|border|asylum"),
    "NATURAL_DISASTER_EROSION": (r"coast|beach|soil|shore|cliff|river|landslide|sand|dune|flood",
                                 r"trust|democra|confidence|rights|support|credib|norm|institution"),
    "DISASTER_FIRE": (r"blaze|wildfire|burn|firefight|house-fire|fire-dep|flames|arson|smoke",
                      r"shoot|gunfire|opened-fire|open-fire|ceasefire|cease-fire|under-fire|fires-back|firing|gunman"),
    "MANMADE_DISASTER_IMPLIED": (r"explos|blast|crash|collaps|derail|spill|leak|accident|disaster",
                                 r"market|stock|election|campaign|game|team|season|player|movie|album|show"),
    "NATURAL_DISASTER_FLOODS": (r"flood|rain|storm|monsoon|water", r"immigra|deport|election"),   # control
}
readable = F.col("slug").rlike(r"/[a-z0-9]+(-[a-z0-9]+){2,}")      # URL contains a hyphenated headline
rows = []
for theme, (good, bad) in C1.items():
    t = gkg.where(F.array_contains("themes", theme) & readable)
    r = t.agg(F.count("*").alias("n"), F.avg(F.col("slug").rlike(good).cast("double")).alias("intended"),
              F.avg(F.col("slug").rlike(bad).cast("double")).alias("noise")).first()
    n, i, b = r.n, r.intended or 0.0, r.noise or 0.0
    rows.append((theme, n, round(100 * i, 1), round(100 * b, 1)))
    control = theme == "NATURAL_DISASTER_FLOODS"
    verdict = ("control: intended meaning dominates" if control and i > b else
               "exclusion SUPPORTED" if b > i else
               "exclusion NOT supported - reconsider" if i > 2 * b else "mixed - inspect sample URLs")
    note("C1", f"{theme} is mostly noise", "% readable URLs: intended vs noise words", f"{100*i:.1f}% vs {100*b:.1f}% (n={n})", verdict)
display(spark.createDataFrame(rows, "theme string, readable_urls long, pct_intended_words double, pct_noise_words double"))
for theme in C1:
    print(theme)
    display(gkg.where(F.array_contains("themes", theme) & readable).select("url").limit(15))

# COMMAND ----------

# MAGIC %md ## C2 — Are theme word-forms the same concept? (co-occurrence on the same article)

# COMMAND ----------

PAIRS = [("NATURAL_DISASTER_EARTHQUAKE", "NATURAL_DISASTER_EARTHQUAKES"),
         ("NATURAL_DISASTER_FLOOD", "NATURAL_DISASTER_FLOODS"),
         ("NATURAL_DISASTER_FLOOD", "NATURAL_DISASTER_FLOODING"),
         ("NATURAL_DISASTER_WILDFIRE", "NATURAL_DISASTER_WILDFIRES")]
rows = []
for a, b in PAIRS:
    r = gkg.agg(F.sum(F.array_contains("themes", a).cast("int")).alias("na"),
                F.sum(F.array_contains("themes", b).cast("int")).alias("nb"),
                F.sum((F.array_contains("themes", a) & F.array_contains("themes", b)).cast("int")).alias("both")).first()
    na, nb, both = r.na or 0, r.nb or 0, r.both or 0
    share = both / max(min(na, nb), 1)
    rows.append((a, b, na, nb, both, round(100 * share, 1)))
    note("C2", f"{a} ~ {b}", "% of the rarer form that also carries the other", f"{100*share:.1f}%",
         "same concept: merge word-forms in theme-level analysis" if share >= 0.3 else
         "mostly separate articles; still the same concept by name - merge for theme analysis")
display(spark.createDataFrame(rows, "theme_a string, theme_b string, articles_a long, articles_b long, both long, pct_overlap double"))

# COMMAND ----------

# MAGIC %md ## C3 — Does URL normalisation merge only true duplicates? (one day of raw mentions)

# COMMAND ----------

raw = (spark.table(f"{BRONZE}.mentions").where((F.col("_ingest_date") == F.lit(AUDIT_DAY)) & F.col("_is_valid"))
       .select(F.col("MentionIdentifier").alias("raw_url")).distinct()
       .withColumn("url_norm", url_norm(F.col("raw_url"))))
groups = raw.groupBy("url_norm").agg(F.countDistinct("raw_url").alias("variants"),
                                     F.slice(F.collect_set("raw_url"), 1, 3).alias("examples"))
r = groups.agg(F.count("*").alias("norm"), F.sum("variants").alias("raw"),
               F.sum((F.col("variants") > 1).cast("int")).alias("merged")).first()
note("C3", "URL normalisation merges only duplicates", f"raw URLs -> normalised URLs on {AUDIT_DAY}",
     f"{r.raw:,} -> {r.norm:,} ({r.merged:,} groups merged)",
     "inspect the merged examples below: same article with tracking/AMP/www variants = OK")
display(groups.where("variants > 1").orderBy(F.rand(SEED)).limit(30))

# COMMAND ----------

# MAGIC %md ## C4 — Are 00:xx UTC stories continuations of the previous day?

# COMMAND ----------

summ = spark.table(f"{GOLD}.story_summary").where(F.col("articles_7d") >= 10).select("story_id", "t0", "start_hour_utc")
prev = (spark.table(f"{GOLD}.thread_daily").select("thread_id", F.col("day").alias("prev_day")).distinct())
c4 = (summ.join(spark.table(f"{GOLD}.story_thread_map"), "story_id")
          .withColumn("prev_day", F.date_sub(F.to_date("t0"), 1))
          .join(prev.withColumn("prev_active", F.lit(1)), ["thread_id", "prev_day"], "left")
          .withColumn("bucket", F.when(F.col("start_hour_utc") == 0, "00:xx")
                                  .when(F.col("start_hour_utc") <= 11, "01-11").otherwise("12-23"))
          .groupBy("bucket").agg(F.count("*").alias("stories"),
                                 F.round(100 * F.avg(F.coalesce("prev_active", F.lit(0))), 1).alias("pct_thread_active_day_before")))
display(c4.orderBy("bucket"))
d = {r.bucket: r.pct_thread_active_day_before for r in c4.collect()}
note("C4", "00:xx stories are continuations", "% whose thread was active the day before (00:xx vs 01-11)",
     f"{d.get('00:xx')}% vs {d.get('01-11')}%",
     "SUPPORTED" if (d.get("00:xx") or 0) > 1.5 * (d.get("01-11") or 1e-9) else "NOT supported - revisit the 00:xx exclusion")

# COMMAND ----------

# MAGIC %md ## C5 — Are "syndicated" groups really copies of one text? (headline slug agreement)

# COMMAND ----------

slug_last = F.regexp_extract(F.regexp_replace("url_norm", r"[?].*$", ""), r"/([^/]+)$", 1)
synd = (gkg.where("is_syndicated").withColumn("day", F.to_date("doc_ts"))
           .withColumn("headline", F.regexp_replace(slug_last, r"(\.html?|\d{5,}|_|-\d+$)", ""))
           .groupBy("day", "content_fp")
           .agg(F.count("*").alias("docs"), F.countDistinct("source_name").alias("outlets"),
                F.countDistinct("headline").alias("distinct_headlines"),
                F.slice(F.collect_set("url"), 1, 3).alias("examples"))
           .where("docs >= 3"))
r = synd.agg(F.count("*").alias("groups"),
             F.avg((F.col("distinct_headlines") <= F.greatest(F.lit(1), F.col("docs") / 3)).cast("double")).alias("agree")).first()
note("C5", "same tone+themes = syndicated copy", "% of sampled groups (>= 3 docs) whose headlines mostly agree",
     f"{100 * (r.agree or 0):.1f}% of {r.groups:,} groups",
     "SUPPORTED" if (r.agree or 0) >= 0.6 else "WEAK - treat syndication feature with caution")
display(synd.orderBy(F.rand(SEED)).limit(20))

# COMMAND ----------

# MAGIC %md ## C6 — Event-date lag: is 30 days a sensible "historical reference" cut-off?

# COMMAND ----------

lag = (spark.table(f"{SILVER}.events").sample(fraction=0.02, seed=SEED)
       .withColumn("lag", F.datediff(F.to_date("date_added_ts"), "event_date"))
       .withColumn("bucket", F.when(F.col("lag") <= 0, "a) same day")
                              .when(F.col("lag") == 1, "b) 1 day")
                              .when(F.col("lag") <= 7, "c) 2-7 days")
                              .when(F.col("lag") <= 30, "d) 8-30 days")
                              .when(F.col("lag") <= 360, "e) 31-360 days")
                              .when(F.col("lag") <= 370, "f) 361-370 days (about 1 year)")
                              .otherwise("g) > 370 days")))
c6 = lag.groupBy("bucket").count().withColumn("pct", F.round(100 * F.col("count") / F.sum("count").over(Window.partitionBy()), 2))
display(c6.orderBy("bucket"))
b = {r.bucket[:2]: r.pct for r in c6.collect()}
note("C6", "30-day cut-off separates current from historical", "% of events lagging 8-30 days vs about 1 year",
     f"{b.get('d)', 0)}% vs {b.get('f)', 0)}%",
     "SUPPORTED: few events sit near the cut-off" if (b.get("d)", 0) or 0) < 2 else "inspect - many events near the cut-off")

# COMMAND ----------

# MAGIC %md ## C7 — Are the other theme groups dominated by one noisy theme?

# COMMAND ----------

excluded = F.array(*[F.lit(x) for x in THEME_EXCLUDE])
ex = gkg.select(F.explode("themes").alias("t")).where(~F.array_contains(excluded, F.col("t")))
for g, prefixes in THEME_GROUPS.items():
    cond = None
    for p in prefixes:
        c = (F.col("t") == p) | F.col("t").startswith(p)
        cond = c if cond is None else (cond | c)
    top = ex.where(cond).groupBy("t").count().orderBy(F.desc("count")).limit(8).collect()
    total = sum(r["count"] for r in top) or 1
    share_top = top[0]["count"] / total if top else 0
    prevalence = gkg.agg(F.avg(has_group(prefixes))).first()[0] or 0
    note("C7", f"theme group '{g}' is meaningful", "share of articles in group; top theme's share of its top-8",
         f"{100*prevalence:.1f}% of articles; top = {top[0]['t'] if top else '-'} ({100*share_top:.0f}%)",
         "inspect: group very common and one theme dominates" if prevalence > 0.3 and share_top > 0.5 else "OK")
    print(g, [(r["t"], r["count"]) for r in top])

# COMMAND ----------

# MAGIC %md ## C8 — Casualty counts: do large parsed numbers match the headlines?

# COMMAND ----------

big = gkg.where(F.col("kill_count") >= 50).select("kill_count", "affect_count", "url").orderBy(F.desc("kill_count"))
display(big.limit(25))
r = gkg.where(F.col("kill_count") >= 50).agg(F.count("*").alias("n"),
        F.avg(F.col("slug").rlike(r"kill|dead|death|die|toll|massacre|attack|strike|bomb|war|quake|flood|crash").cast("double")).alias("match")).first()
note("C8", "V2Counts casualty parsing is correct", "% of articles with >= 50 killed whose URL mentions death/violence/disaster",
     f"{100 * (r.match or 0):.1f}% (n={r.n})", "SUPPORTED" if (r.match or 0) >= 0.5 else "inspect the URLs above")

# COMMAND ----------

# MAGIC %md ## C9 — Random multi-event stories: one happening each? (eyeball)

# COMMAND ----------

multi = (events_with_stories().where(~F.col("story_id").startswith("ev_"))      # refined stories after 05b (D23)
         .groupBy("story_id").agg(F.count("*").alias("events"),
              F.collect_set("actor1_name").alias("actor1"), F.collect_set("actor2_name").alias("actor2"),
              F.collect_set("event_code").alias("event_codes"), F.collect_set("action_geo_fullname").alias("places"),
              F.size(F.collect_set("source_url")).alias("source_articles"),
              F.slice(F.collect_set("source_url"), 1, 3).alias("source_urls"))
         .where("events >= 3"))
display(multi.orderBy(F.rand(SEED)).limit(30))
print("Stories built from 2+ source articles (the hard case; 6 of 17 were clean before 05b):")
display(multi.where("source_articles >= 2").orderBy(F.rand(SEED)).limit(30))
note("C9", "multi-event stories = one happening", "manual check of 30 random stories", "see table", "record your judgement in the doc")

# COMMAND ----------

# MAGIC %md ## Summary (copy into the report's validation section)

# COMMAND ----------

display(spark.createDataFrame(results, "check string, assumption string, metric string, value string, verdict string"))