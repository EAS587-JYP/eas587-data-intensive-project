# Databricks notebook source
# MAGIC %md
# MAGIC # 00_config — shared parameters, schemas and helpers
# MAGIC
# MAGIC Every other notebook starts with `%run ./00_config`. Nothing in this notebook reads or writes GDELT data.
# MAGIC
# MAGIC **What it does**
# MAGIC 1. Creates the `start_date` / `end_date` widgets (also settable as job parameters).
# MAGIC 2. Holds every path, column list and threshold the pipeline uses (decisions D1–D15 in the runbook doc).
# MAGIC 3. Creates the schemas `gdelt_bronze`, `gdelt_silver`, `gdelt_gold`, `gdelt_ops` and the two ops tables if missing.
# MAGIC 4. Defines small helpers: `days_in_range`, `log_run`, `completed_days`, `record_dq`.

# COMMAND ----------

# ---------------------------------------------------------------
# 1. Run parameters (widgets). Dates are inclusive, UTC, YYYY-MM-DD.
# ---------------------------------------------------------------
dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-06-28", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")

import datetime as _dt
import uuid as _uuid


def _utcnow():
    """Current UTC time as a naive datetime (Spark TIMESTAMP)."""
    return _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None)

START_DATE = _dt.date.fromisoformat(dbutils.widgets.get("start_date").strip())
END_DATE = _dt.date.fromisoformat(dbutils.widgets.get("end_date").strip())
FORCE_RERUN = dbutils.widgets.get("force_rerun") == "true"

COVERAGE_START = _dt.date(2026, 6, 15)   # first day with raw archives
COVERAGE_END = _dt.date(2026, 11, 14)    # last day with raw archives (inclusive)

assert START_DATE <= END_DATE, "start_date must be on or before end_date"
assert COVERAGE_START <= START_DATE and END_DATE <= COVERAGE_END, (
    f"Dates must be within {COVERAGE_START} .. {COVERAGE_END}"
)

RUN_ID = _utcnow().strftime("%Y%m%dT%H%M%SZ") + "_" + _uuid.uuid4().hex[:6]

# COMMAND ----------

# ---------------------------------------------------------------
# 2. Locations
# ---------------------------------------------------------------
CATALOG = "workspace"
RAW_ROOT = "/Volumes/workspace/gdelt/gdelt_direct_raw"
ARCHIVE_ROOT = f"{RAW_ROOT}/archives"                 # archives/YYYY/MM/DD/<interval>/<interval><suffix>
AUDIT_CHECKPOINT_ROOT = f"{RAW_ROOT}/final_audit_v1_1"  # day_YYYYMMDD.json from notebook 03

BRONZE = f"{CATALOG}.gdelt_bronze"
SILVER = f"{CATALOG}.gdelt_silver"
GOLD = f"{CATALOG}.gdelt_gold"
OPS = f"{CATALOG}.gdelt_ops"

DATASETS = ("events", "mentions", "gkg")
SUFFIXES = {
    "events": ".export.CSV.zip",
    "mentions": ".mentions.CSV.zip",
    "gkg": ".gkg.csv.zip",
}

BATCH_DAYS = 7   # days per Spark read/write in 01_bronze (~2,016 ZIPs, ~9 GiB expanded)

# COMMAND ----------

# ---------------------------------------------------------------
# 3. Raw column layouts (GDELT 2.0 / GKG 2.1 order, files have no header)
# ---------------------------------------------------------------
def _actor(n):
    return [f"Actor{n}{s}" for s in (
        "Code", "Name", "CountryCode", "KnownGroupCode", "EthnicCode",
        "Religion1Code", "Religion2Code", "Type1Code", "Type2Code", "Type3Code")]

def _geo(prefix):
    return [f"{prefix}_{s}" for s in (
        "Type", "FullName", "CountryCode", "ADM1Code", "ADM2Code", "Lat", "Long", "FeatureID")]

RAW_COLUMNS = {
    "events": (
        ["GLOBALEVENTID", "SQLDATE", "MonthYear", "Year", "FractionDate"]
        + _actor(1) + _actor(2)
        + ["IsRootEvent", "EventCode", "EventBaseCode", "EventRootCode", "QuadClass",
           "GoldsteinScale", "NumMentions", "NumSources", "NumArticles", "AvgTone"]
        + _geo("Actor1Geo") + _geo("Actor2Geo") + _geo("ActionGeo")
        + ["DATEADDED", "SOURCEURL"]
    ),
    "mentions": [
        "GLOBALEVENTID", "EventTimeDate", "MentionTimeDate", "MentionType",
        "MentionSourceName", "MentionIdentifier", "SentenceID", "Actor1CharOffset",
        "Actor2CharOffset", "ActionCharOffset", "InRawText", "Confidence",
        "MentionDocLen", "MentionDocTone", "MentionDocTranslationInfo", "Extras",
    ],
    "gkg": [
        "GKGRECORDID", "DATE", "SourceCollectionIdentifier", "SourceCommonName",
        "DocumentIdentifier", "Counts", "V2Counts", "Themes", "V2Themes", "Locations",
        "V2Locations", "Persons", "V2Persons", "Organizations", "V2Organizations",
        "V2Tone", "Dates", "GCAM", "SharingImage", "RelatedImages", "SocialImageEmbeds",
        "SocialVideoEmbeds", "Quotations", "AllNames", "Amounts", "TranslationInfo", "Extras",
    ],
}
assert [len(RAW_COLUMNS[d]) for d in DATASETS] == [61, 16, 27]

# Columns written to Bronze (decision D3: GKG keeps 12 of 27).
BRONZE_KEEP = {
    "events": RAW_COLUMNS["events"],
    "mentions": RAW_COLUMNS["mentions"],
    "gkg": [
        "GKGRECORDID", "DATE", "SourceCollectionIdentifier", "SourceCommonName",
        "DocumentIdentifier", "V2Counts", "V2Themes", "V2Locations", "V2Persons",
        "V2Organizations", "V2Tone", "TranslationInfo",
    ],
}

# COMMAND ----------

# ---------------------------------------------------------------
# 4. Analysis thresholds (decisions D5–D9). Change here only.
# ---------------------------------------------------------------
FOLLOW_UP_HOURS = 168           # 7-day attention window per story
SMOOTH_HOURS = 3                # rolling mean for fade/peak detection
FADE_FRACTION = 0.10            # faded = below 10% of first peak ...
FADE_MIN_HOURS = 24             # ... for at least 24 consecutive hours (12h let the daily news cycle create fake comebacks)
COMEBACK_FRACTION = 0.25        # comeback = later hour >= 25% of first peak ...
COMEBACK_MIN_ARTICLES = 3       # ... and at least 3 articles in that hour
ELIGIBLE_MIN_ARTICLES = 10      # ML eligibility: >= 10 distinct articles in 7 days
ELIGIBLE_MIN_PEAK = 3           # ... and >= 3 in the peak hour
LABEL_LAST_DAY = COVERAGE_END - _dt.timedelta(days=7)   # 2026-11-07: last day with full follow-up

# Model A (sustained vs flash within the UTC day), decisions D16/D16b/D18.
# GDELT links >99.5% of mentions within the event's UTC calendar day (slice: 0.424% of 3,643,441 raw mentions fall
# later; story coverage drops to ~0 exactly at 00:00 UTC). So the label window must end before UTC midnight for
# every story: only stories starting 01:00-11:59 UTC are used, and the label covers hours 6-11 after the start.
# Stories starting at 00:xx are excluded: 6x the usual count, consistent with yesterday's stories being
# re-registered as new events right after midnight (continuations, not new stories).
EARLY_HOURS = 3                 # predict at hour 3; features use only hours 0-2
EARLY_MIN_ARTICLES = 5          # population: >= 5 distinct articles in hours 0-2 ...
EARLY_MIN_PEAK = 2              # ... and >= 2 in the busiest of those hours
SUSTAIN_FROM_HOUR = 6           # label window: hours 6 ...
SUSTAIN_TO_HOUR = 12            # ... to 11 (end exclusive)
SUSTAIN_MIN_ARTICLES = 3        # sustained = >= 3 articles in that window
START_HOUR_MIN = 1                              # exclude 00:xx starts (midnight re-registrations)
START_HOUR_MAX = 24 - SUSTAIN_TO_HOUR - 1       # = 11: start + 12 h always ends before UTC midnight

# Topic threads (decision D19). A thread = events with the same specific actor pair (either order), CAMEO root
# code and location, on ANY day. Needed because GDELT starts a new event ID every UTC day, so multi-day attention,
# comebacks and Model B can only be measured across events. Daily counts (immune to the overnight cycle).
EPISODE_GAP_DAYS = 30           # a thread silent for > 30 days starts a new episode
THREAD_FOLLOW_DAYS = 30         # follow each episode for 30 days from its first day
THREAD_FADE_FRAC = 0.10         # faded = below 10% of the running peak day ...
THREAD_FADE_DAYS = 2            # ... for >= 2 consecutive days (one quiet weekend day is not a fade)
THREAD_CB_FRAC = 0.25           # comeback = a later day with >= 25% of the first-wave peak day ...
THREAD_CB_MIN = 5               # ... and >= 5 articles
THREAD_MIN_ARTICLES = 20        # eligible episode: >= 20 articles in 30 days ...
THREAD_MIN_PEAK_DAY = 10        # ... and >= 10 on its busiest day

# Story refinement with article text (05b_silver_story_refine, D23). The E4 key (day + actor pair + root code +
# place) lumps unrelated happenings together (audit C9: 6 of 17 multi-article stories clean). Inside each key
# group, two events stay in one story only if they share an article or their headline TF-IDF vectors are similar.
STORY_SIM_MIN = 0.30            # cosine between two events' TF-IDF vectors needed to link them (calibrated in 11)
STORY_LINKAGE = "average"       # D26: a group joins a story only if its AVERAGE score with the story's events is
                                #   >= STORY_SIM_MIN ("single" = any one link, which chained unrelated events: C9/13)
SHARED_ARTICLE_SCORE = 0.6      # score of a pair reported by the same article (cosine if higher); < 1 so one shared
                                #   round-up article cannot glue two otherwise unrelated groups together
AVG_LINKAGE_MAX_EVENTS = 4000   # bigger key groups fall back to single linkage at SHARED_ARTICLE_SCORE
EVENT_TOP_TOKENS = 30           # keep an event's 30 heaviest tokens (bounds the pair join)
IDF_SAMPLE = 0.20               # share of all articles used to count document frequency
ENTITY_MAX = 10                 # GKG persons / orgs per article added as tokens
THREAD_SAME_SIM = 0.05          # comeback vs first wave cosine for "same story" (11 part B: best F1, precision 0.89; D25)

# COMMAND ----------

# ---------------------------------------------------------------
# 5. Schemas and ops tables (idempotent)
# ---------------------------------------------------------------
for _schema in (BRONZE, SILVER, GOLD, OPS):
    # Only try to create a missing schema, so users with access but no CREATE SCHEMA right can still run this.
    if not spark.catalog.databaseExists(_schema):
        spark.sql(f"CREATE SCHEMA {_schema}")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {OPS}.pipeline_runs (
  run_id STRING, notebook STRING, dataset STRING, day DATE, status STRING,
  rows_written BIGINT, rows_quarantined BIGINT, rows_expected BIGINT,
  started_at TIMESTAMP, finished_at TIMESTAMP, message STRING
)""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {OPS}.dq_results (
  run_id STRING, notebook STRING, dataset STRING, rule_id STRING, description STRING,
  start_date DATE, end_date DATE, rows_in BIGINT, rows_affected BIGINT, action STRING,
  recorded_at TIMESTAMP
)""")

# COMMAND ----------

# ---------------------------------------------------------------
# 6. Helpers
# ---------------------------------------------------------------
def days_in_range(start=None, end=None):
    """List of dates from start to end inclusive."""
    start, end = start or START_DATE, end or END_DATE
    return [start + _dt.timedelta(days=i) for i in range((end - start).days + 1)]


def log_run(notebook, dataset, day, status, rows_written=None, rows_quarantined=None,
            rows_expected=None, started_at=None, message=None):
    """Append one row to ops.pipeline_runs."""
    from pyspark.sql import Row
    now = _utcnow()
    row = Row(run_id=RUN_ID, notebook=notebook, dataset=dataset, day=day, status=status,
              rows_written=rows_written, rows_quarantined=rows_quarantined,
              rows_expected=rows_expected, started_at=started_at or now, finished_at=now,
              message=message)
    spark.createDataFrame([row], schema=spark.table(f"{OPS}.pipeline_runs").schema) \
        .write.mode("append").saveAsTable(f"{OPS}.pipeline_runs")


def log_runs(rows):
    """Append many pipeline_runs rows at once (list of dicts)."""
    if not rows:
        return
    schema = spark.table(f"{OPS}.pipeline_runs").schema
    now = _utcnow()
    data = [tuple({**{"run_id": RUN_ID, "finished_at": now}, **r}.get(f.name) for f in schema.fields)
            for r in rows]
    spark.createDataFrame(data, schema=schema).write.mode("append").saveAsTable(f"{OPS}.pipeline_runs")


DONE_STATUSES = ("SUCCESS", "CHECK")   # CHECK = written, but row count differs from the audit; review it


def completed_days(notebook, dataset):
    """Days whose latest pipeline_runs status is SUCCESS or CHECK for this notebook/dataset."""
    statuses = ", ".join(f"'{s}'" for s in DONE_STATUSES)
    rows = spark.sql(f"""
        SELECT day FROM (
          SELECT day, status,
                 row_number() OVER (PARTITION BY day ORDER BY finished_at DESC) AS rn
          FROM {OPS}.pipeline_runs WHERE notebook = '{notebook}' AND dataset = '{dataset}'
        ) WHERE rn = 1 AND status IN ({statuses})""").collect()
    return {r.day for r in rows}


def overwrite_window(df, table, start=None, end=None, partition_col="_ingest_date"):
    """Write df into table, replacing only rows whose partition_col is in [start, end]. Re-runs never duplicate."""
    start, end = start or START_DATE, end or END_DATE
    writer = df.write.format("delta").partitionBy(partition_col)
    if spark.catalog.tableExists(table):
        writer.mode("overwrite").option(
            "replaceWhere", f"{partition_col} >= DATE'{start}' AND {partition_col} <= DATE'{end}'"
        ).saveAsTable(table)
    else:
        writer.mode("overwrite").saveAsTable(table)


def url_norm(col):
    """Rule M3: normalise an article URL so trivial variants count as one article.
    Lowercase; drop scheme, www./m./amp. host prefixes, #fragments, tracking parameters,
    AMP path suffixes and trailing slashes / ? / &."""
    from pyspark.sql import functions as F
    u = F.lower(F.trim(col))
    u = F.regexp_replace(u, r"^[a-z]+://", "")
    u = F.regexp_replace(u, r"^(www\d?|m|mobile|amp)\.", "")
    u = F.regexp_replace(u, r"#.*$", "")
    u = F.regexp_replace(u, r"(?<=[?&])(utm_[^=&]*|fbclid|gclid|mc_cid|mc_eid|cmpid|ocid|smid|outputtype)=[^&]*&?", "")
    u = F.regexp_replace(u, r"/amp(/|\.html)?(?=$|\?)", "")
    u = F.regexp_replace(u, r"/+(?=\?)", "")
    u = F.regexp_replace(u, r"[?&/]+$", "")
    return F.when(u == "", None).otherwise(u)


def url_domain(norm_col):
    """Host part of a normalised URL (text before the first '/')."""
    from pyspark.sql import functions as F
    return F.regexp_extract(norm_col, r"^([^/?]+)", 1)


def analyze_curve(counts, fade_frac=0.10, fade_min=12, cb_frac=0.25, cb_min=3, smooth=3):
    """Shared by story curves (hourly, 06) and topic threads (daily, 06b).
    counts: attention per time step since the start (index = step, length = observed steps).
    Fade = smoothed curve below fade_frac x running peak for fade_min steps.
    Comeback = a later step with smoothed >= cb_frac x first-wave peak and raw >= cb_min.
    Returns first-wave peak, fade, comeback and wave statistics."""
    import numpy as np
    c = np.asarray(counts, dtype=float)
    n = len(c)
    k = max(int(smooth), 1)
    s = np.convolve(c, np.ones(k) / k, mode="same") if k > 1 else c.copy()   # centred moving average

    def find_fade(start, ref_peak=None):
        """First hour h >= start where s stays below fade_frac * peak for fade_min hours.
        peak = running max since start (wave 1) or the fixed first-wave peak (later waves)."""
        run_max = 0.0
        for h in range(start, n - fade_min + 1):
            run_max = max(run_max, s[h])
            peak = ref_peak if ref_peak is not None else run_max
            if peak > 0 and h > start and np.all(s[h:h + fade_min] < fade_frac * peak):
                return h
        return None

    out = dict(peak1_smoothed=float(s.max()) if n else 0.0, peak1_raw=int(c.max()) if n else 0,
               peak1_hour=int(s.argmax()) if n else 0, faded=False, fade_start_hour=None,
               articles_before_fade=int(c.sum()), comeback=False, comeback_hour=None,
               secondary_peak_ratio=None, time_between_peaks=None, n_waves=1)
    fade = find_fade(0)
    if fade is None:
        return out
    p1 = float(s[:fade].max())
    out.update(peak1_smoothed=p1, peak1_raw=int(c[:fade].max()), peak1_hour=int(s[:fade].argmax()),
               faded=True, fade_start_hour=int(fade), articles_before_fade=int(c[:fade].sum()))

    # later waves: rise back to >= cb_frac * p1 (with >= cb_min raw articles), then fade again
    pos, waves, first_cb = fade, 1, None
    while pos < n:
        cand = [j for j in range(pos, n) if s[j] >= cb_frac * p1 and c[j] >= cb_min]
        if not cand:
            break
        j = cand[0]
        waves += 1
        nxt = find_fade(j, ref_peak=p1)
        end = nxt if nxt is not None else n
        if first_cb is None:
            seg = s[j:end]
            first_cb = (j, int(j + seg.argmax()), float(seg.max()))
        if nxt is None:
            break
        pos = nxt
    if first_cb:
        j, peak2_hour, peak2 = first_cb
        out.update(comeback=True, comeback_hour=int(j), secondary_peak_ratio=peak2 / p1,
                   time_between_peaks=int(peak2_hour - out["peak1_hour"]), n_waves=waves)
    return out


# GKG theme groups: a theme belongs to a group if it equals or starts with one of these prefixes.
THEME_GROUPS = {
    "crisis":   ["CRISISLEX_"],
    "conflict": ["ARMEDCONFLICT", "KILL", "MILITARY", "TERROR", "REBELLION", "SECURITY_SERVICES", "WMD", "UNREST_", "PROTEST", "SEIGE", "BLOCKADE"],
    "disaster": ["NATURAL_DISASTER", "MANMADE_DISASTER"],
    "health":   ["HEALTH_", "EPIDEMIC", "TAX_DISEASE"],          # D22: MEDICAL dropped (generic, 72% of the group)
    "refugees": ["REFUGEES", "DISPLACED"],                        # D22: IMMIGRATION dropped (mostly US immigration politics)
    "politics": ["ELECTION", "LEGISLATION", "GENERAL_GOVERNMENT", "LEADER", "TAX_FNCACT_PRESIDENT", "DEMOCRACY"],
    "economy":  ["ECON_", "TRADE", "TAX_ECON"],
    "crime":    ["CRIME", "ARREST", "TRIAL", "CORRUPTION", "TAX_FNCACT_POLICE"],
}
# Themes excluded from every group (D21, confirmed by audit D22 in 12_assumption_checks, 5% GKG sample):
#   MANMADE_DISASTER_IMPLIED - on 77k sampled articles; disaster words 6.0% vs unrelated words 5.6% -> no signal.
#   NATURAL_DISASTER_ICE     - immigration-agency words 23.0% vs weather words 3.5% -> mostly ICE the agency.
#   NATURAL_DISASTER_EROSION - sample URLs mostly figurative ("erosion" of trust/support); the literal cases
#                              (trails, coastline) are slow processes, not acute disasters. Kept out.
# DISASTER_FIRE was on this list but is not in any group (no NATURAL_/MANMADE_ prefix), so excluding it changed
# nothing; removed for clarity. The audit also showed it is mostly real fires (23.4% vs 1.5%).
THEME_EXCLUDE = ["MANMADE_DISASTER_IMPLIED", "NATURAL_DISASTER_ICE", "NATURAL_DISASTER_EROSION"]

# GDELT parses numbers out of text, so V2Counts holds junk such as "2 trillion electron volts" coded as KILL
# (audit C8). Per-article counts above these caps are treated as missing in Gold (D22).
COUNT_CAP = {"kill": 1e6, "wound": 1e6, "arrest": 1e6, "kidnap": 1e6, "affect": 1e9}


def clean_count(t):
    """Per-article casualty count with implausible values (above COUNT_CAP) set to null."""
    from pyspark.sql import functions as F
    c = F.col(f"{t}_count")
    return F.when(c <= F.lit(COUNT_CAP[t]), c)


def canonical_theme(col):
    """Merge word-forms of disaster themes for theme-level analysis (audit C2: EARTHQUAKE/EARTHQUAKES,
    FLOOD/FLOODS/FLOODING/FLOODED, WILDFIRE/WILDFIRES share ~50% of their articles). Strips a trailing
    S / ING / ED from NATURAL_DISASTER_* themes when at least 4 letters remain."""
    from pyspark.sql import functions as F
    return F.regexp_replace(col, r"^(NATURAL_DISASTER_[A-Z_]{4,}?)(ING|ED|S)$", "$1")


ACTOR_TYPES = ["GOV", "BUS", "MIL", "CVL", "COP", "REB", "OPP", "JUD", "NGO", "IGO", "MED", "EDU"]
# Two-letter domain endings used as generic names rather than countries (e.g. .io, .tv), so they say nothing
# about where an outlet is based. .com/.org/.net are also unknown-origin and simply do not count as foreign.
GENERIC_CCTLDS = ["io", "co", "tv", "me", "ly", "fm", "ai", "cc", "to", "gg"]


def has_group(prefixes):
    """1.0 if any theme in the row's `themes` array equals or starts with one of the prefixes, else 0.0."""
    from pyspark.sql import functions as F
    cond = " OR ".join([f"t = '{p}' OR startswith(t, '{p}')" for p in prefixes])
    excluded = ", ".join(f"'{x}'" for x in THEME_EXCLUDE)
    return F.expr(f"exists(themes, t -> ({cond}) AND NOT array_contains(array({excluded}), t))").cast("double")


# ---- Article text (D23): headline words from the URL + GKG names, weighted by TF-IDF -----------------------
URL_STOPWORDS = sorted(set("""
a about above after again against all also am amid an and any are as at be because been before being below between
both but by can could did do does doing down during each few for from further had has have having he her here hers
him his how i if in into is it its itself just me more most my no nor not now of off on once only or other our out
over own same she should so some such than that the their them then there these they this those through to too
under until up very was we were what when where which while who whom why will with would you your yours
says said say saying new news article articles story stories html htm php aspx asp shtml cms index amp www com
local world national international nation politics political business sports sport opinion opinions editorial
entertainment lifestyle life content category categories section latest breaking video videos live update updates
watch read full report reports today week year years day days time times photos photo gallery wire wirestory
press release releases newsroom blog blogs post posts page pages feature features headlines headline top home
january february march april may june july august september october november december
monday tuesday wednesday thursday friday saturday sunday
us usa uk one two three first last via per amp
""".split()))


def headline_tokens(url_col):
    """Words of the headline slug in a normalised URL: path only, lower case, letters only, 3-30 chars, no stop
    words. Number-only or non-Latin URLs give an empty array (those articles can only link through shared events)."""
    from pyspark.sql import functions as F
    path = F.regexp_replace(F.regexp_replace(url_col, r"^[^/]*", ""), r"[?#].*$", "")
    stop = F.array(*[F.lit(w) for w in URL_STOPWORDS])
    words = F.split(F.lower(path), r"[^a-z0-9]+")
    return F.array_distinct(F.filter(words, lambda w: w.rlike(r"^[a-z]{3,30}$") & ~F.array_contains(stop, w)))


def entity_tokens(persons_col, orgs_col, k=None):
    """GKG persons / organisations as single tokens (p_ali_raza, o_united_nations), at most k of each."""
    from pyspark.sql import functions as F
    k = k or ENTITY_MAX
    norm = lambda pre, c: F.transform(F.slice(F.coalesce(c, F.array().cast("array<string>")), 1, k),
                                      lambda x: F.concat(F.lit(pre), F.regexp_replace(F.lower(F.trim(x)), r"[^a-z0-9]+", "_")))
    return F.array_distinct(F.concat(norm("p_", persons_col), norm("o_", orgs_col)))


def tfidf_vectors(doc_tokens, idf, key_cols, top=None):
    """doc_tokens: rows (key_cols..., token) for one or many articles per key. Returns (key_cols..., token, w):
    each article counts once per token, weights = idf, summed per key and L2-normalised; top-N tokens kept.
    Tokens missing from the idf table (unseen in the sample) get the largest idf."""
    from pyspark.sql import functions as F, Window
    max_idf = idf.agg(F.max("idf")).first()[0] or 1.0
    v = (doc_tokens.join(idf, "token", "left")
         .withColumn("idf", F.coalesce("idf", F.lit(max_idf)))
         .groupBy(*key_cols, "token").agg(F.sum("idf").alias("w")))
    norm = F.sqrt(F.sum(F.col("w") * F.col("w")).over(Window.partitionBy(*key_cols)))
    v = v.withColumn("w", F.col("w") / norm)
    if top:
        v = (v.withColumn("_r", F.row_number().over(Window.partitionBy(*key_cols).orderBy(F.desc("w"), "token")))
              .where(F.col("_r") <= top).drop("_r"))
    return v


def events_with_stories():
    """silver.events with story_id = the refined story (05b) where one exists; the key-level id is kept as
    story_key. Falls back to the key-level id when 05b has not run."""
    from pyspark.sql import functions as F
    ev = spark.table(f"{SILVER}.events").withColumnRenamed("story_id", "story_key")
    if spark.catalog.tableExists(f"{SILVER}.story_map_refined"):
        m = spark.table(f"{SILVER}.story_map_refined").select("global_event_id", F.col("story_id").alias("_sid"))
        ev = ev.join(m, "global_event_id", "left")
    else:
        ev = ev.withColumn("_sid", F.lit(None).cast("string"))
    return ev.withColumn("story_id", F.coalesce("_sid", "story_key")).drop("_sid")


def build_story_articles(mentions):
    """M5: one row per (story, article), earliest mention of the story in that article (03, rebuilt by 05b)."""
    from pyspark.sql import functions as F
    first_cols = ["mention_ts", "global_event_id", "domain", "source_name", "event_ts", "max_confidence",
                  "in_raw_text", "doc_len", "doc_tone", "is_translated", "src_lang", "left_censored"]
    return (mentions.groupBy("story_id", "url_norm")
            .agg(F.min(F.struct(*first_cols)).alias("first"),
                 F.countDistinct("global_event_id").alias("n_events_in_article"),
                 F.sum("n_sentences").alias("n_sentences"))
            .select("story_id", "url_norm", "first.*", "n_events_in_article", "n_sentences")
            .withColumn("mention_date", F.to_date("mention_ts")))


def record_dq(notebook, dataset, rule_id, description, rows_in, rows_affected, action):
    """Append one data-quality rule result to ops.dq_results (these counts go in the report)."""
    schema = spark.table(f"{OPS}.dq_results").schema
    data = [(RUN_ID, notebook, dataset, rule_id, description, START_DATE, END_DATE,
             int(rows_in), int(rows_affected), action, _utcnow())]
    spark.createDataFrame(data, schema=schema).write.mode("append").saveAsTable(f"{OPS}.dq_results")
    print(f"[{rule_id}] {description}: {rows_affected:,} of {rows_in:,} rows -> {action}")

# COMMAND ----------

print(f"Run {RUN_ID}: {START_DATE} .. {END_DATE} ({len(days_in_range())} days), force_rerun={FORCE_RERUN}")
print(f"Tables: {BRONZE} | {SILVER} | {GOLD} | {OPS}")
