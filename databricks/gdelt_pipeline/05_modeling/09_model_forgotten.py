# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 09_model_forgotten — Model B: "Which crises lose media attention too fast?"
# MAGIC
# MAGIC **Task.** For crisis topic-thread episodes (rule D20 below), model the *days until attention fades* from **severity only**:
# MAGIC Goldstein, QuadClass, CAMEO root code, conflict/disaster/crisis/health/refugee theme shares, casualty counts,
# MAGIC tone and actor types. Coverage volume and geography are left out **on purpose**, so the model says how long a
# MAGIC crisis *this severe* usually holds attention, regardless of where it happens.
# MAGIC
# MAGIC **Why threads (D19).** At event level "time to fade" mostly meant "time to UTC midnight" (D18), so Model B uses
# MAGIC `gdelt_gold.thread_features` (daily attention per topic thread, 30-day follow-up). Episodes that may have started
# MAGIC before Jun 15 (`left_censored`) are excluded.
# MAGIC
# MAGIC **Crisis rule (D20).** Mostly material conflict (QuadClass 4 share ≥ 0.5), or disaster / refugee theme share
# MAGIC ≥ 0.2, or mass casualties (≥ 10 killed or ≥ 100 affected in one article) **in a conflict episode** (main
# MAGIC QuadClass 3 or 4; D24). Covariates are chosen per fit (no
# MAGIC constant columns, ≥ 10 cases for each 0/1 value) so early, small folds do not make the fit singular.
# MAGIC
# MAGIC **Model.** Cox proportional hazards (`lifelines`), with episodes that never faded treated as right-censored at
# MAGIC their observed days. Validated on rolling weekly folds with the concordance index (C-index; 0.5 = random).
# MAGIC
# MAGIC **Forgotten score** = expected median days to fade − actual days to fade, for crises that faded.
# MAGIC Large positive = faded much sooner than its severity predicts → candidate "forgotten crisis".
# MAGIC
# MAGIC **Outputs.** `gdelt_gold.forgotten_crises` (ranked list with actors, place and country),
# MAGIC `gdelt_gold.forgotten_fold_metrics`, `gdelt_gold.forgotten_hazard_ratios`; MLflow experiment `/Shared/gdelt_forgotten`.

# COMMAND ----------

# MAGIC %pip install -q lifelines

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-06-28", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import numpy as np
import pandas as pd
import mlflow
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

NOTEBOOK = "09_model_forgotten"
FEATURES = f"{GOLD}.thread_features"
EXPERIMENT = "/Shared/gdelt_forgotten"
PENALIZER = 0.1
MIN_TRAIN_WEEKS = 2
TOP_ROOTS = ["14", "17", "18", "19", "20"]   # protest, coerce, assault, fight, mass violence (others = baseline)

SEVERITY = ["goldstein_min", "goldstein_mean", "quad4_share", "event_tone_mean", "gkg_tone_negative",
            "theme_conflict_share", "theme_disaster_share", "theme_crisis_share", "theme_health_share",
            "theme_refugees_share", "log_kill", "log_wound", "log_affect", "log_kidnap",
            "actor_gov", "actor_mil", "actor_reb", "actor_cvl", "actor_cop"] + [f"root_{r}" for r in TOP_ROOTS]

# COMMAND ----------

# ---------------------------------------------------------------
# 1. Load crisis stories and build severity covariates
# ---------------------------------------------------------------
cols = ["episode_id", "thread_id", "fold_week", "start_day", "days_to_fade", "faded", "fully_observed",
        "articles_30d", "w1_domains", "action_country", "event_root_code", "quad_class", "quad4_share",
        "actor1_name", "actor2_name", "location_name", "goldstein_min", "goldstein_mean",
        "event_tone_mean", "gkg_tone_negative", "theme_conflict_share", "theme_disaster_share",
        "theme_crisis_share", "theme_health_share", "theme_refugees_share", "kill_max", "wound_max",
        "affect_max", "kidnap_max", "actor_gov", "actor_mil", "actor_reb", "actor_cvl", "actor_cop"]
pdf = spark.table(FEATURES).where("NOT left_censored").select(*cols).toPandas()
n_all = len(pdf)

# Crisis rule (D20). The thread-level flag from 06b marked 86% of eligible episodes as crises (over 30 days of
# articles, some article almost always mentions a death), so Model B uses a stricter rule: mostly material
# conflict, or substantial disaster/refugee coverage, or mass casualties.
z = lambda c: pd.to_numeric(pdf[c], errors="coerce").fillna(0)
# D24: the casualty clause only counts when the episode itself is conflict (QuadClass 3/4). Otherwise a
# Poland-Russia consultation whose articles mention the war's death toll became a "forgotten crisis".
conflict_like = pd.to_numeric(pdf["quad_class"], errors="coerce").isin([3, 4])
clauses = {
    "material conflict (quad4 share >= 0.5)": z("quad4_share") >= 0.5,
    "disaster theme share >= 0.2": z("theme_disaster_share") >= 0.2,
    "refugee theme share >= 0.2": z("theme_refugees_share") >= 0.2,
    "casualties (>= 10 killed / >= 100 affected) in a conflict episode":
        ((z("kill_max") >= 10) | (z("affect_max") >= 100)) & conflict_like,
}
crisis = np.logical_or.reduce(list(clauses.values()))
for name, c in clauses.items():
    print(f"  {name}: {int(c.sum()):,} episodes ({int((c & ~np.logical_or.reduce([v for k, v in clauses.items() if k != name])).sum()):,} only by this clause)")
pdf = pdf[crisis].reset_index(drop=True)
print(f"Crisis rule keeps {len(pdf):,} of {n_all:,} eligible, non-left-censored episodes ({100 * len(pdf) / max(n_all, 1):.1f}%)")

for t in ("kill", "wound", "affect", "kidnap"):
    pdf[f"log_{t}"] = np.log1p(pd.to_numeric(pdf[f"{t}_max"], errors="coerce").fillna(0).clip(lower=0))
for r in TOP_ROOTS:
    pdf[f"root_{r}"] = (pdf["event_root_code"].astype(str) == r).astype(float)
for c in SEVERITY:
    pdf[c] = pd.to_numeric(pdf[c], errors="coerce").astype(float)
    pdf[c] = pdf[c].fillna(pdf[c].median() if pdf[c].notna().any() else 0.0)
pdf["duration"] = pd.to_numeric(pdf["days_to_fade"], errors="coerce").clip(lower=1)
pdf["event"] = pdf["faded"].astype(bool).astype(int)
pdf = pdf[pdf["duration"].notna()].reset_index(drop=True)
# drop constant columns (e.g. a root code absent from the slice) so the fit stays well-posed
covs = [c for c in SEVERITY if pdf[c].std() > 0]

# Attempt 2 (D27): country context from 14_secondary_data (World Bank + RSF), joined on the FIPS country code.
# Used only to compare C-index; the forgotten score stays severity-only, so context can EXPLAIN the gap.
CONTEXT = []
if spark.catalog.tableExists(f"{GOLD}.country_context"):
    ctx = spark.table(f"{GOLD}.country_context").select("fips", "gdp_pc", "internet_pct", "rsf_score", "population").toPandas()
    ctx["ctx_log_gdp_pc"] = np.log(pd.to_numeric(ctx.gdp_pc, errors="coerce"))
    ctx["ctx_internet_pct"] = pd.to_numeric(ctx.internet_pct, errors="coerce")
    ctx["ctx_rsf_score"] = pd.to_numeric(ctx.rsf_score, errors="coerce")
    ctx["ctx_log_population"] = np.log(pd.to_numeric(ctx.population, errors="coerce"))
    cc = ["ctx_log_gdp_pc", "ctx_internet_pct", "ctx_rsf_score", "ctx_log_population"]
    pdf = pdf.merge(ctx[["fips"] + cc], left_on="action_country", right_on="fips", how="left").drop(columns="fips")
    pdf["ctx_missing"] = pdf[cc].isna().any(axis=1).astype(float)
    print(f"Country context matched for {100 * (1 - pdf.ctx_missing.mean()):.1f}% of crisis episodes")
    for c in cc:
        pdf[c] = pdf[c].fillna(pdf[c].median())
    CONTEXT = [c for c in cc + ["ctx_missing"] if pdf[c].std() > 0]
weeks = sorted(pdf.fold_week.unique())
print(f"Crisis episodes: {len(pdf):,} | faded (event observed): {pdf.event.sum():,} | weeks: {weeks} | covariates: {len(covs)}")

# COMMAND ----------

# ---------------------------------------------------------------
# 2. Rolling weekly folds: C-index on the next week
# ---------------------------------------------------------------
def usable_covariates(train, cands=None):
    """Covariates estimable on THIS training set: not constant, and 0/1 columns need >= 10 cases of each value.
    Chosen per fit because a rare indicator (e.g. root_20, mass violence) can be all-zero in an early fold,
    which makes the Cox fit singular."""
    keep = []
    for c in (cands or covs):
        col = train[c]
        if col.std() <= 1e-9:
            continue
        if set(col.dropna().unique()) <= {0.0, 1.0} and min(col.sum(), len(col) - col.sum()) < 10:
            continue
        keep.append(c)
    return keep


def fit_cox(train, cands=None):
    use = usable_covariates(train, cands)
    cph = CoxPHFitter(penalizer=PENALIZER)
    cph.fit(train[use + ["duration", "event"]], duration_col="duration", event_col="event",
            fit_options={"step_size": 0.5})          # smaller Newton steps: more robust convergence
    cph.covs_used_ = use
    return cph


mlflow.set_experiment(EXPERIMENT)


def run_folds(cands, variant):
    rows = []
    with mlflow.start_run(run_name=f"rolling_weekly_folds_{variant}"):
        mlflow.log_params({"penalizer": PENALIZER, "covariates": len(cands), "variant": variant,
                           "fade_days": THREAD_FADE_DAYS, "follow_days": THREAD_FOLLOW_DAYS})
        for k in weeks:
            train, test = pdf[pdf.fold_week < k], pdf[pdf.fold_week == k]
            if train.fold_week.nunique() < MIN_TRAIN_WEEKS or test.event.sum() < 10:
                print(f"[{variant}] week {k}: skipped (train weeks={train.fold_week.nunique()}, test fades={test.event.sum()})")
                continue
            m = fit_cox(train, cands)
            risk = m.predict_partial_hazard(test[m.covs_used_]).to_numpy().ravel()
            # higher hazard = fades sooner, so negate for concordance with duration
            c = concordance_index(test.duration, -risk, test.event)
            rows.append(dict(variant=variant, fold_week=int(k), train_rows=len(train), test_rows=len(test),
                             test_events=int(test.event.sum()), c_index=float(c)))
            with mlflow.start_run(run_name=f"{variant}_week_{k}", nested=True):
                mlflow.log_metric("c_index", float(c))
            print(f"[{variant}] week {k}: C-index {c:.3f} on {len(test):,} crisis episodes ({len(m.covs_used_)} covariates)")
        if rows:
            mlflow.log_metric("mean_c_index", float(np.mean([r["c_index"] for r in rows])))
    return rows


fold_rows = run_folds(covs, "severity")
if CONTEXT:
    fold_rows += run_folds(covs + CONTEXT, "severity_plus_context")
if fold_rows:
    fm = pd.DataFrame(fold_rows)
    spark.createDataFrame(fm).write.mode("overwrite").option("overwriteSchema", "true") \
        .saveAsTable(f"{GOLD}.forgotten_fold_metrics")
    display(fm.groupby("variant").c_index.agg(["count", "mean", "std"]).reset_index())
    display(fm)
else:
    print("No fold could be evaluated yet (needs >= 3 weeks). Expected on the 2-week slice.")

# COMMAND ----------

# ---------------------------------------------------------------
# 3. Final model on all crisis stories: hazard ratios + expected lifespan
# ---------------------------------------------------------------
cph = fit_cox(pdf)
hr = cph.summary.reset_index().rename(columns={"covariate": "feature"})[
    ["feature", "coef", "exp(coef)", "p", "exp(coef) lower 95%", "exp(coef) upper 95%"]]
hr.columns = ["feature", "coef", "hazard_ratio", "p_value", "hr_lower_95", "hr_upper_95"]
hr = hr.sort_values("hazard_ratio")
spark.createDataFrame(hr).write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{GOLD}.forgotten_hazard_ratios")

with mlflow.start_run(run_name="final_model"):
    mlflow.log_params({"penalizer": PENALIZER, "rows": len(pdf), "events": int(pdf.event.sum()),
                       "covariates_used": ",".join(cph.covs_used_)})
    mlflow.log_metric("train_c_index", float(cph.concordance_index_))
    fig, ax = plt.subplots(figsize=(7, 8)); cph.plot(ax=ax); plt.tight_layout()
    mlflow.log_figure(fig, "hazard_ratios.png"); plt.close(fig)
print(f"Train C-index: {cph.concordance_index_:.3f}  (hazard ratio < 1 = holds attention longer)")
display(hr)
if CONTEXT:   # attempt 2: what country context adds (hazard ratios per unit of each context variable)
    cph_ctx = fit_cox(pdf, covs + CONTEXT)
    hr_ctx = cph_ctx.summary.reset_index().rename(columns={"covariate": "feature"})[
        ["feature", "coef", "exp(coef)", "p", "exp(coef) lower 95%", "exp(coef) upper 95%"]]
    hr_ctx.columns = ["feature", "coef", "hazard_ratio", "p_value", "hr_lower_95", "hr_upper_95"]
    spark.createDataFrame(hr_ctx.sort_values("hazard_ratio")).write.mode("overwrite").option("overwriteSchema", "true") \
        .saveAsTable(f"{GOLD}.forgotten_hazard_ratios_ctx")
    print(f"Severity + context: train C-index {cph_ctx.concordance_index_:.3f}")
    display(hr_ctx[hr_ctx.feature.str.startswith("ctx_")])

# COMMAND ----------

# ---------------------------------------------------------------
# 4. Forgotten-crisis score and ranked list
# ---------------------------------------------------------------
expected = cph.predict_median(pdf[cph.covs_used_]).replace([np.inf], THREAD_FOLLOW_DAYS).clip(upper=THREAD_FOLLOW_DAYS)
pdf["expected_days_to_fade"] = expected.to_numpy().ravel()
pdf["forgotten_gap_days"] = np.where(pdf.event == 1, pdf.expected_days_to_fade - pdf.duration, np.nan)
pdf["severity_rank_pct"] = pdf["expected_days_to_fade"].rank(pct=True)   # high = long expected attention

ranked = (pdf[pdf.event == 1].sort_values("forgotten_gap_days", ascending=False)
          [["episode_id", "thread_id", "start_day", "action_country", "event_root_code", "actor1_name",
            "actor2_name", "location_name", "goldstein_min", "kill_max", "affect_max", "articles_30d",
            "w1_domains", "duration", "expected_days_to_fade", "forgotten_gap_days", "severity_rank_pct"]]
          .rename(columns={"duration": "actual_days_to_fade"}))
ranked["forgotten_rank"] = np.arange(1, len(ranked) + 1)
ranked["event_root_code"] = ranked["event_root_code"].astype(str)

spark.createDataFrame(ranked).write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{GOLD}.forgotten_crises")
record_dq(NOTEBOOK, "gold", "M-B", "Faded crisis episodes ranked by forgotten score", len(pdf), len(ranked), "score")
display(spark.sql(f"SELECT * FROM {GOLD}.forgotten_crises ORDER BY forgotten_rank LIMIT 25"))