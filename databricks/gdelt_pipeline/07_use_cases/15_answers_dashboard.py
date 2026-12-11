# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 15_answers_dashboard — one small table per research question + the dashboard's data
# MAGIC
# MAGIC Every chart in the AI/BI dashboard (`dashboard/gdelt_attention.lvdash.json`) reads one `gdelt_gold.dash_*`
# MAGIC table built here, so the dashboard is cheap to refresh and every number in the report is reproducible from
# MAGIC one notebook. Re-run this after any change to Gold or the models (about 3–5 minutes).
# MAGIC
# MAGIC | Question | Table(s) | Unit |
# MAGIC | --- | --- | --- |
# MAGIC | Q1 negative tone vs sustained coverage | `dash_q1_tone_story`, `dash_q1_tone_thread` | story (Model A population), thread episode |
# MAGIC | Q2 independent sources vs persistence | `dash_q2_domains`, `dash_q2_syndication` | story |
# MAGIC | Q3 flash vs sustained themes | `dash_q3_themes` | story |
# MAGIC | Q4 recurring long-lasting themes | `dash_q4_theme_threads` | thread episode |
# MAGIC | Q5 / Q7 US second waves: peaks, size, timing | `dash_q57_us`, `dash_q7_gap` | thread episode (same-story comebacks, D25) |
# MAGIC | Q6 actor types | `dash_q6_actors` | thread episode |
# MAGIC | Q8 what brings a story back | `dash_q8_triggers` | LLM-judged comebacks, re-weighted |
# MAGIC | Models, quality, pipeline | `dash_model_a_*`, `dash_model_b_*`, `dash_forgotten_top`, `dash_story_purity`, `dash_pipeline_counts`, `dash_daily_volume`, `dash_avg_curve`, `dash_lifespan` | |

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-11-14", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import functions as F

NOTEBOOK = "15_answers_dashboard"
G, S, O = GOLD, SILVER, OPS
started = _utcnow()
built = []


def make(name, sql):
    """Build gdelt_gold.<name> from a query and show it."""
    df = spark.sql(sql)
    df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{G}.{name}")
    n = spark.table(f"{G}.{name}").count()
    built.append((name, n))
    print(f"{G}.{name}: {n:,} rows")
    display(spark.table(f"{G}.{name}").limit(50))


GROUPS = list(THEME_GROUPS)                     # crisis, conflict, disaster, health, refugees, politics, economy, crime
ACTORS = [a.lower() for a in ACTOR_TYPES]
STORY = f"{G}.story_features_early"             # Model A population, labelled stories only
THREAD = f"{G}.thread_features"                 # eligible thread episodes
LABELLED = "label_comeback IS NOT NULL"         # labelled + faded episodes (06b)

# COMMAND ----------

# MAGIC %md ## Q1 — Does negative tone go with sustained coverage?

# COMMAND ----------

make("dash_q1_tone_story", f"""
  SELECT decile, ROUND(MIN(w1_tone_min), 2) AS tone_from, ROUND(MAX(w1_tone_min), 2) AS tone_to,
         COUNT(*) AS stories, ROUND(AVG(label_sustained), 4) AS sustained_rate
  FROM (SELECT w1_tone_min, label_sustained, NTILE(10) OVER (ORDER BY w1_tone_min) AS decile
        FROM {STORY} WHERE label_sustained IS NOT NULL AND w1_tone_min IS NOT NULL)
  GROUP BY decile ORDER BY decile""")

make("dash_q1_tone_thread", f"""
  SELECT decile, ROUND(MIN(w1_tone_min), 2) AS tone_from, ROUND(MAX(w1_tone_min), 2) AS tone_to,
         COUNT(*) AS episodes, ROUND(AVG(days_to_fade), 3) AS mean_days_to_fade,
         ROUND(AVG(label_comeback_same), 4) AS comeback_same_story_rate
  FROM (SELECT *, NTILE(10) OVER (ORDER BY w1_tone_min) AS decile FROM {THREAD}
        WHERE {LABELLED} AND w1_tone_min IS NOT NULL)
  GROUP BY decile ORDER BY decile""")

# COMMAND ----------

# MAGIC %md ## Q2 — Do more independent sources mean longer persistence?

# COMMAND ----------

make("dash_q2_domains", f"""
  SELECT bucket, MIN(w1_domains) AS sort_key, COUNT(*) AS stories, ROUND(AVG(label_sustained), 4) AS sustained_rate
  FROM (SELECT w1_domains, label_sustained,
               CASE WHEN w1_domains <= 2 THEN '1) 1-2' WHEN w1_domains <= 4 THEN '2) 3-4' WHEN w1_domains <= 8 THEN '3) 5-8'
                    WHEN w1_domains <= 16 THEN '4) 9-16' WHEN w1_domains <= 32 THEN '5) 17-32' ELSE '6) 33+' END AS bucket
        FROM {STORY} WHERE label_sustained IS NOT NULL)
  GROUP BY bucket ORDER BY sort_key""")

make("dash_q2_syndication", f"""
  SELECT bucket, COUNT(*) AS stories, ROUND(AVG(label_sustained), 4) AS sustained_rate
  FROM (SELECT label_sustained,
               CASE WHEN gkg_syndicated_share IS NULL THEN 'unknown' WHEN gkg_syndicated_share = 0 THEN '0 none'
                    WHEN gkg_syndicated_share <= 0.25 THEN '1 up to 25%' WHEN gkg_syndicated_share <= 0.5 THEN '2 25-50%'
                    ELSE '3 over 50%' END AS bucket
        FROM {STORY} WHERE label_sustained IS NOT NULL)
  GROUP BY bucket ORDER BY bucket""")

# COMMAND ----------

# MAGIC %md ## Q3 — Which themes are flash vs sustained? (mean theme share in the first hours)

# COMMAND ----------

stack = ", ".join(f"'{g}', theme_{g}_share" for g in GROUPS)
make("dash_q3_themes", f"""
  WITH t AS (SELECT label_sustained, stack({len(GROUPS)}, {stack}) AS (theme_group, share)
             FROM {STORY} WHERE label_sustained IS NOT NULL)
  SELECT theme_group,
         ROUND(AVG(CASE WHEN label_sustained = 0 THEN share END), 4) AS flash_share,
         ROUND(AVG(CASE WHEN label_sustained = 1 THEN share END), 4) AS sustained_share,
         ROUND(AVG(CASE WHEN label_sustained = 1 THEN share END) / AVG(CASE WHEN label_sustained = 0 THEN share END), 3)
           AS sustained_to_flash_ratio
  FROM t GROUP BY theme_group ORDER BY sustained_to_flash_ratio DESC""")

# COMMAND ----------

# MAGIC %md ## Q4 — Which themes keep coming back? (dominant theme of a thread episode's first wave)

# COMMAND ----------

shares = ", ".join(f"coalesce(theme_{g}_share, 0)" for g in GROUPS)
pick = " ".join(f"WHEN coalesce(theme_{g}_share, 0) = top THEN '{g}'" for g in GROUPS)
make("dash_q4_theme_threads", f"""
  WITH t AS (SELECT *, greatest({shares}) AS top FROM {THREAD} WHERE {LABELLED})
  SELECT CASE WHEN top < 0.2 THEN 'no dominant theme' ELSE CASE {pick} END END AS dominant_theme,
         COUNT(*) AS episodes, ROUND(AVG(days_to_fade), 3) AS mean_days_to_fade,
         ROUND(AVG(label_comeback), 4) AS comeback_rate_raw, ROUND(AVG(label_comeback_same), 4) AS comeback_same_story_rate
  FROM t GROUP BY 1 ORDER BY comeback_same_story_rate DESC""")

# COMMAND ----------

# MAGIC %md ## Q5 / Q7 — US second waves: how many peaks, how big, how far apart?

# COMMAND ----------

make("dash_q57_us", f"""
  SELECT CASE WHEN is_us THEN 'United States' ELSE 'Elsewhere' END AS region,
         COUNT(*) AS episodes,
         ROUND(AVG(label_comeback), 4) AS comeback_rate_raw,
         ROUND(AVG(label_comeback_same), 4) AS comeback_same_story_rate,
         ROUND(AVG(CASE WHEN label_comeback_same = 1 THEN n_waves END), 2) AS mean_peaks_if_back,
         ROUND(AVG(CASE WHEN label_comeback_same = 1 THEN secondary_peak_ratio END), 3) AS mean_second_peak_size,
         PERCENTILE(CASE WHEN label_comeback_same = 1 THEN days_between_peaks END, 0.5) AS median_days_between_peaks
  FROM {THREAD} WHERE {LABELLED} GROUP BY 1""")

make("dash_q7_gap", f"""
  SELECT days_between_peaks, CASE WHEN is_us THEN 'United States' ELSE 'Elsewhere' END AS region,
         COUNT(*) AS comebacks
  FROM {THREAD} WHERE label_comeback_same = 1 GROUP BY 1, 2 ORDER BY 1, 2""")

# COMMAND ----------

# MAGIC %md ## Q6 — Which actor types hold attention or come back?

# COMMAND ----------

astack = ", ".join(f"'{a}', actor_{a}" for a in ACTORS)
make("dash_q6_actors", f"""
  WITH t AS (SELECT days_to_fade, label_comeback_same, stack({len(ACTORS)}, {astack}) AS (actor_type, present)
             FROM {THREAD} WHERE {LABELLED})
  SELECT upper(actor_type) AS actor_type, COUNT(*) AS episodes,
         ROUND(AVG(days_to_fade), 3) AS mean_days_to_fade,
         ROUND(AVG(label_comeback_same), 4) AS comeback_same_story_rate
  FROM t WHERE present = 1 GROUP BY 1 ORDER BY episodes DESC""")

# COMMAND ----------

# MAGIC %md ## Q8 — What brings a story back? (LLM labels from 11 part B, re-weighted to all comebacks)

# COMMAND ----------

if spark.catalog.tableExists(f"{O}.ai_labels_comebacks"):
    make("dash_q8_triggers", f"""
      WITH pop AS (SELECT LEAST(FLOOR(c.comeback_similarity * 10), 9) AS bucket, COUNT(*) AS n
                   FROM {G}.thread_comeback_sim c JOIN {G}.thread_episodes e USING (episode_id)
                   WHERE e.labelled AND c.comeback_similarity IS NOT NULL GROUP BY 1),
           judged AS (SELECT bucket, COUNT(*) AS j FROM {O}.ai_labels_comebacks GROUP BY bucket),
           lab AS (SELECT bucket, is_us, split(answer, '[|]')[0] AS label,
                          regexp_replace(split(answer, '[|]')[1], '[^A-Z_]', '') AS trigger_type
                   FROM {O}.ai_labels_comebacks),
           w AS (SELECT CASE WHEN is_us THEN 'United States' ELSE 'Elsewhere' END AS region, trigger_type,
                        SUM(pop.n / judged.j) AS weighted, COUNT(*) AS judged_rows
                 FROM lab JOIN pop USING (bucket) JOIN judged USING (bucket)
                 WHERE label LIKE 'SAME%' GROUP BY 1, 2)
      SELECT region, trigger_type, judged_rows, ROUND(weighted, 1) AS weighted_comebacks,
             ROUND(weighted / SUM(weighted) OVER (PARTITION BY region), 4) AS share
      FROM w ORDER BY region, share DESC""")

# COMMAND ----------

# MAGIC %md ## Attention curves and lifespans

# COMMAND ----------

make("dash_avg_curve", f"""
  WITH k AS (SELECT episode_id, CASE WHEN label_comeback_same = 1 THEN 'came back (same story)'
                                     WHEN label_comeback = 1 THEN 'recurrence only'
                                     ELSE 'no comeback' END AS kind
             FROM {THREAD} WHERE {LABELLED})
  SELECT d.day_idx, k.kind, ROUND(AVG(d.articles / e.peak_day_articles), 4) AS mean_share_of_peak,
         COUNT(DISTINCT d.episode_id) AS episodes
  FROM {G}.thread_daily d JOIN k USING (episode_id) JOIN {G}.thread_episodes e USING (episode_id)
  WHERE d.day_idx < {THREAD_FOLLOW_DAYS} GROUP BY 1, 2 ORDER BY 1, 2""")

make("dash_lifespan", f"""
  SELECT lifespan_class, COUNT(*) AS stories, ROUND(AVG(articles_7d), 1) AS mean_articles
  FROM {G}.story_summary WHERE eligible GROUP BY 1 ORDER BY stories DESC""")

# COMMAND ----------

# MAGIC %md ## Models

# COMMAND ----------

make("dash_model_a_folds", f"""
  SELECT fold_week, metric, value FROM {G}.sustained_fold_metrics
  LATERAL VIEW stack(3, 'model PR-AUC', pr_auc, 'article-count rule PR-AUC', pr_auc_heuristic,
                        'base rate (chance)', base_rate) s AS metric, value
  ORDER BY fold_week, metric""")
make("dash_model_a_shap", f"SELECT feature, ROUND(mean_abs_shap, 4) AS mean_abs_shap FROM {G}.sustained_shap_importance "
                          f"ORDER BY mean_abs_shap DESC LIMIT 15")
make("dash_model_a_summary", f"""
  SELECT metric, value FROM (SELECT AVG(pr_auc) a, AVG(base_rate) b, AVG(pr_auc_heuristic) h, AVG(roc_auc) r,
                                    AVG(precision_top5) p, AVG(pr_auc_us) u, AVG(pr_auc_nonus) n,
                                    CAST(COUNT(*) AS DOUBLE) f
                             FROM {G}.sustained_fold_metrics)
  LATERAL VIEW stack(9, '1 PR-AUC', ROUND(a, 3), '2 base rate (chance)', ROUND(b, 3), '3 article-count rule PR-AUC', ROUND(h, 3),
                        '4 lift over chance', ROUND(a / b, 2), '5 ROC-AUC', ROUND(r, 3), '6 precision in top 5%', ROUND(p, 3),
                        '7 PR-AUC, US stories', ROUND(u, 3), '8 PR-AUC, non-US stories', ROUND(n, 3),
                        '9 weekly test folds', f) s AS metric, value""")

make("dash_model_b_folds", f"SELECT variant, fold_week, ROUND(c_index, 4) AS c_index FROM {G}.forgotten_fold_metrics "
                           f"ORDER BY variant, fold_week")
ctx_hr = (f"UNION ALL SELECT 'severity + context' AS model, feature, hazard_ratio, hr_lower_95, hr_upper_95, p_value "
          f"FROM {G}.forgotten_hazard_ratios_ctx WHERE feature LIKE 'ctx_%'"
          if spark.catalog.tableExists(f"{G}.forgotten_hazard_ratios_ctx") else "")
make("dash_model_b_hr", f"""
  SELECT model, feature, ROUND(hazard_ratio, 3) AS hazard_ratio, ROUND(hr_lower_95, 3) AS lo, ROUND(hr_upper_95, 3) AS hi,
         p_value FROM (SELECT 'severity' AS model, feature, hazard_ratio, hr_lower_95, hr_upper_95, p_value
                       FROM {G}.forgotten_hazard_ratios {ctx_hr})""")
fc = f"{G}.forgotten_crises_ctx" if spark.catalog.tableExists(f"{G}.forgotten_crises_ctx") else f"{G}.forgotten_crises"
ctx_cols = ("coalesce(wb_name, rsf_country, action_country) AS country, income_group, rsf_class,"
            if fc.endswith("_ctx") else "action_country AS country,")
make("dash_forgotten_top", f"""
  SELECT forgotten_rank, start_day, {ctx_cols} actor1_name, actor2_name, location_name, event_root_code,
         kill_max, articles_30d, actual_days_to_fade, ROUND(expected_days_to_fade, 1) AS expected_days_to_fade,
         ROUND(forgotten_gap_days, 1) AS forgotten_gap_days
  FROM {fc} ORDER BY forgotten_rank LIMIT 50""")

# COMMAND ----------

# MAGIC %md ## Pipeline and quality

# COMMAND ----------

# Bronze row counts come from the ingestion log (rows written per day) instead of scanning the raw tables, which
# hold hundreds of millions of rows; Silver and Gold tables are counted directly.
counts = [("bronze", f"gdelt_bronze.{r.dataset}", int(r.rows)) for r in spark.sql(f"""
    SELECT dataset, SUM(rows_written) AS rows FROM (
      SELECT dataset, day, rows_written, row_number() OVER (PARTITION BY dataset, day ORDER BY finished_at DESC) AS rn
      FROM {OPS}.pipeline_runs WHERE notebook = '01_bronze' AND status IN ('SUCCESS', 'CHECK') AND rows_written IS NOT NULL)
    WHERE rn = 1 GROUP BY dataset""").collect()]
for layer, t in [("silver", f"{S}.events"), ("silver", f"{S}.mentions"), ("silver", f"{S}.gkg_docs"),
                 ("silver", f"{S}.story_articles"), ("gold", f"{G}.story_summary"), ("gold", f"{G}.thread_episodes"),
                 ("gold", f"{G}.thread_features"), ("gold", f"{G}.story_features_early"), ("gold", f"{G}.forgotten_crises")]:
    if spark.catalog.tableExists(t):
        counts.append((layer, t.split(".")[-2] + "." + t.split(".")[-1], spark.table(t).count()))
stories = spark.table(f"{S}.story_articles").select("story_id").distinct().count()
counts.append(("silver", "stories (distinct story_id)", stories))
spark.createDataFrame(counts, "layer string, table_name string, rows long").write.format("delta").mode("overwrite") \
    .option("overwriteSchema", "true").saveAsTable(f"{G}.dash_pipeline_counts")
built.append(("dash_pipeline_counts", len(counts)))
display(spark.table(f"{G}.dash_pipeline_counts"))

make("dash_daily_volume", f"""
  SELECT day, series, value FROM (
    SELECT coalesce(e.day, a.day) AS day, e.events, a.articles
    FROM (SELECT _ingest_date AS day, COUNT(*) AS events FROM {S}.events GROUP BY 1) e
    FULL OUTER JOIN (SELECT mention_date AS day, COUNT(DISTINCT url_norm) AS articles FROM {S}.story_articles
                     WHERE mention_date BETWEEN '{COVERAGE_START}' AND '{COVERAGE_END}' GROUP BY 1) a ON e.day = a.day)
  LATERAL VIEW stack(2, 'events', events, 'articles', articles) s AS series, value
  ORDER BY day, series""")

if spark.catalog.tableExists(f"{O}.ai_labels_story_purity"):
    make("dash_story_purity", f"""
      SELECT CASE version WHEN 'before' THEN '1 coded key only (before)' WHEN 'after' THEN '2 + headline similarity'
                          ELSE '3 + average linkage (final)' END AS version,
             COUNT(*) AS judged, ROUND(100 * AVG(CASE WHEN answer LIKE 'YES%' THEN 1 ELSE 0 END), 1) AS pct_one_happening
      FROM {O}.ai_labels_story_purity WHERE answer RLIKE '^(YES|NO)' GROUP BY 1 ORDER BY 1""")

log_runs([{"notebook": NOTEBOOK, "dataset": "gold", "day": None, "status": "SUCCESS", "started_at": started,
           "rows_written": len(built), "message": ", ".join(n for n, _ in built)}])
display(spark.createDataFrame(built, "table_name string, rows long"))

# COMMAND ----------

