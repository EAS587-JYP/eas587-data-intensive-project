# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 08_model_sustained — Model A: "Will this story outlast its first few hours?"
# MAGIC
# MAGIC **Task.** Three hours after a story starts, predict whether it is still covered 6–11 hours after it started
# MAGIC (≥ 3 articles) or flashes out. Only stories starting 01:00–11:59 UTC, so the label window always ends
# MAGIC before UTC midnight, where GDELT stops linking articles to events (D18). LightGBM, explained with SHAP.
# MAGIC Thresholds are in `00_config` (EARLY_*, SUSTAIN_*, START_HOUR_*); base rate on the slice ≈ 22%.
# MAGIC Answers Q1–Q4 and Q6 predictively (which tone, sources, themes and actor types keep attention).
# MAGIC
# MAGIC **Why this target (D16).** GDELT links articles to an event for about a day, so event-level "comebacks" were
# MAGIC almost absent (2 of 18,426 on the slice) and only ~0.1% had coverage on days 1–5. Within the news day the
# MAGIC data is reliable and the target is learnable (D16b).
# MAGIC
# MAGIC **Data.** `gdelt_gold.story_features_early`: stories starting 01:00–11:59 UTC with ≥ 5 articles in hours 0–2.
# MAGIC Features use only those hours, so there is no leakage.
# MAGIC
# MAGIC **Validation (D10).** Rolling weekly folds: train on all weeks before week *k*, test on week *k*. Sustained stories
# MAGIC are rare, so the main metric is **PR-AUC** (average precision), compared with two baselines: the base rate
# MAGIC (random ranking) and a one-feature heuristic (rank by number of articles in the early hours).
# MAGIC Every fold also reports PR-AUC and base rate for **US and non-US stories separately**, because GDELT's
# MAGIC sources lean towards US outlets and the daily news rhythm differs by region.
# MAGIC
# MAGIC **Outputs.**
# MAGIC - MLflow experiment `/Shared/gdelt_sustained` (one run per fold + a final run with SHAP plots)
# MAGIC - `gdelt_gold.sustained_scores`: out-of-fold probability for labelled stories, final-model probability for
# MAGIC   live stories (label window not yet complete), and each story's top 3 SHAP drivers
# MAGIC - `gdelt_gold.sustained_fold_metrics`, `gdelt_gold.sustained_shap_importance`

# COMMAND ----------

# MAGIC %pip install -q lightgbm shap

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
import lightgbm as lgb
import mlflow
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

NOTEBOOK = "08_model_sustained"
FEATURES = f"{GOLD}.story_features_early"
SEED = 42
MIN_TRAIN_WEEKS = 2          # first fold trains on at least 2 weeks
MIN_TEST_POSITIVES = 5       # skip folds whose test week has too few positives to score
TOP_COUNTRIES = 30           # other countries grouped as "OTHER"
EXPERIMENT = "/Shared/gdelt_sustained"

CATEGORICAL = ["event_root_code", "quad_class", "action_country"]
NUMERIC = [
    # early hours only (nothing later: lifespan, later_articles, articles_7d would leak the label)
    "early_peak", *[f"w1_h{h}" for h in range(EARLY_HOURS)], "w1_articles", "w1_domains", "w1_languages",
    "w1_translated_share", "w1_articles_first_2h", "w1_speed_share_2h", "w1_tone_mean", "w1_tone_min",
    "w1_sentences_mean", "w1_confidence_mean", "w1_doc_len_mean",
    # GKG
    "gkg_docs", "theme_crisis_share", "theme_conflict_share", "theme_disaster_share", "theme_health_share",
    "theme_refugees_share", "theme_politics_share", "theme_economy_share", "theme_crime_share",
    "gkg_themes_per_doc", "gkg_tone_mean", "gkg_tone_positive", "gkg_tone_negative", "gkg_polarity",
    "gkg_activity_density", "gkg_word_count", "kill_max", "wound_max", "affect_max", "arrest_max", "kidnap_max",
    "gkg_countries_mentioned", "gkg_syndicated_share",
    # event (CAMEO)
    "n_events", "goldstein_min", "goldstein_mean", "event_tone_mean", "is_root_event", "city_level_share",
    "actor_gov", "actor_bus", "actor_mil", "actor_cvl", "actor_cop", "actor_reb", "actor_opp", "actor_jud",
    "actor_ngo", "actor_igo", "actor_med", "actor_edu",
    # timing: UTC start hour and local hour at the event location (separates "night where it happened"
    # from "night for US outlets"), day of week
    "start_hour_utc", "local_start_hour", "start_dow",   # start_hour_utc is 1-11 by design (D18)
    # outlet origin (approximate, from domain endings) - how international the early coverage is
    "w1_foreign_cctld_share", "w1_cctld_countries",
]
PARAMS = dict(objective="binary", learning_rate=0.05, n_estimators=400, num_leaves=31, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
              verbose=-1)

# COMMAND ----------

# ---------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------
LABEL = "label_sustained"
cols = ["story_id", "fold_week", "start_date", LABEL, "is_live", "is_us"] + CATEGORICAL + NUMERIC
pdf = spark.table(FEATURES).where(f"{LABEL} IS NOT NULL OR is_live").select(*cols).toPandas()

top_c = pdf["action_country"].value_counts().head(TOP_COUNTRIES).index
pdf["action_country"] = pdf["action_country"].where(pdf["action_country"].isin(top_c), "OTHER")
for c in CATEGORICAL:
    pdf[c] = pdf[c].astype("string").fillna("NA").astype("category")
for c in NUMERIC:
    pdf[c] = pd.to_numeric(pdf[c], errors="coerce").astype("float32")
X_COLS = CATEGORICAL + NUMERIC

lab = pdf[pdf[LABEL].notna()].copy()
lab["y"] = lab[LABEL].astype(int)
live = pdf[pdf["is_live"] == True].copy()
weeks = sorted(lab["fold_week"].unique())
print(f"Labelled stories: {len(lab):,} | sustained: {lab.y.sum():,} ({100 * lab.y.mean():.2f}%) | "
      f"weeks: {weeks} | live stories to score: {len(live):,}")
display(lab.groupby("fold_week").agg(stories=("y", "size"), sustained=("y", "sum"), rate=("y", "mean")).reset_index())

# COMMAND ----------

# ---------------------------------------------------------------
# 2. Rolling weekly folds
# ---------------------------------------------------------------
def fit(train):
    pos = max(int(train.y.sum()), 1)
    # up-weight the rare positives (capped so a handful of positives cannot dominate)
    model = lgb.LGBMClassifier(**PARAMS, scale_pos_weight=min((len(train) - pos) / pos, 50.0))
    model.fit(train[X_COLS], train.y, categorical_feature=CATEGORICAL)
    return model


def precision_recall_at(y, score, frac):
    k = max(int(round(len(y) * frac)), 1)
    top = np.argsort(-score)[:k]
    tp = y[top].sum()
    return tp / k, tp / max(y.sum(), 1)


mlflow.set_experiment(EXPERIMENT)
fold_rows, oof = [], []
with mlflow.start_run(run_name="rolling_weekly_folds") as parent:
    mlflow.log_params({**PARAMS, "early_hours": EARLY_HOURS, "early_min_articles": EARLY_MIN_ARTICLES,
                       "sustain_window": f"{SUSTAIN_FROM_HOUR}-{SUSTAIN_TO_HOUR}", "sustain_min_articles": SUSTAIN_MIN_ARTICLES,
                       "n_features": len(X_COLS)})
    for k in weeks:
        train, test = lab[lab.fold_week < k], lab[lab.fold_week == k]
        if train.fold_week.nunique() < MIN_TRAIN_WEEKS or test.y.sum() < MIN_TEST_POSITIVES or train.y.sum() < 10:
            print(f"week {k}: skipped (train weeks={train.fold_week.nunique()}, test positives={test.y.sum()})")
            continue
        model = fit(train)
        p = model.predict_proba(test[X_COLS])[:, 1]
        y = test.y.to_numpy()
        heur = test["w1_articles"].fillna(0).to_numpy()
        p5, r5 = precision_recall_at(y, p, 0.05)
        row = dict(fold_week=int(k), train_rows=len(train), test_rows=len(test), test_positives=int(y.sum()),
                   base_rate=float(y.mean()), pr_auc=float(average_precision_score(y, p)),
                   roc_auc=float(roc_auc_score(y, p)), pr_auc_heuristic=float(average_precision_score(y, heur)),
                   precision_top5=float(p5), recall_top5=float(r5))
        row["pr_auc_lift"] = row["pr_auc"] / max(row["base_rate"], 1e-9)
        # Same metrics for US and non-US stories separately: does the model work as well outside the US?
        us = test["is_us"].fillna(False).astype(bool).to_numpy()
        for name, mask in (("us", us), ("nonus", ~us)):
            ok = mask.sum() > 0 and 0 < y[mask].sum() < mask.sum()
            row[f"base_rate_{name}"] = float(y[mask].mean()) if mask.sum() else float("nan")
            row[f"pr_auc_{name}"] = float(average_precision_score(y[mask], p[mask])) if ok else float("nan")
            row[f"rows_{name}"] = int(mask.sum())
        fold_rows.append(row)
        oof.append(pd.DataFrame({"story_id": test.story_id.values, "score": p, "score_type": "out_of_fold"}))
        with mlflow.start_run(run_name=f"week_{k}", nested=True):
            mlflow.log_metrics({m: v for m, v in row.items() if isinstance(v, float)})
        print(f"week {k}: PR-AUC {row['pr_auc']:.3f} (base {row['base_rate']:.3f}, heuristic "
              f"{row['pr_auc_heuristic']:.3f}), ROC-AUC {row['roc_auc']:.3f}, P@5% {p5:.3f}")

    if fold_rows:
        fm = pd.DataFrame(fold_rows)
        summary = {f"mean_{m}": float(fm[m].mean()) for m in
                   ["pr_auc", "pr_auc_heuristic", "base_rate", "pr_auc_lift", "roc_auc", "precision_top5", "recall_top5",
                    "pr_auc_us", "pr_auc_nonus", "base_rate_us", "base_rate_nonus"]}
        mlflow.log_metrics({k: v for k, v in summary.items() if v == v})   # skip NaN
        spark.createDataFrame(fm).write.mode("overwrite").option("overwriteSchema", "true") \
            .saveAsTable(f"{GOLD}.sustained_fold_metrics")
        display(fm)
        print({k: round(v, 4) for k, v in summary.items()})
    else:
        print("No fold could be evaluated yet (needs >= 3 labelled weeks with positives). "
              "This is expected on the 2-week slice; the final model below still trains for a code test.")

# COMMAND ----------

# ---------------------------------------------------------------
# 3. Final model on all labelled weeks + SHAP
# ---------------------------------------------------------------
final = fit(lab)
explainer = shap.TreeExplainer(final)
sample = lab.sample(min(len(lab), 5000), random_state=SEED)
sv = explainer.shap_values(sample[X_COLS])
sv = sv[1] if isinstance(sv, list) else sv

importance = (pd.DataFrame({"feature": X_COLS, "mean_abs_shap": np.abs(sv).mean(axis=0)})
                .sort_values("mean_abs_shap", ascending=False))
spark.createDataFrame(importance).write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{GOLD}.sustained_shap_importance")

with mlflow.start_run(run_name="final_model") as run:
    mlflow.log_params({**PARAMS, "train_rows": len(lab), "positives": int(lab.y.sum())})
    shap.summary_plot(sv, sample[X_COLS], show=False, max_display=20)
    plt.tight_layout(); mlflow.log_figure(plt.gcf(), "shap_summary.png"); plt.close()
    shap.summary_plot(sv, sample[X_COLS], plot_type="bar", show=False, max_display=20)
    plt.tight_layout(); mlflow.log_figure(plt.gcf(), "shap_importance_bar.png"); plt.close()
    try:
        mlflow.set_registry_uri("databricks-uc")
        mlflow.lightgbm.log_model(final.booster_, "model", input_example=sample[X_COLS].head(5),
                                  registered_model_name=f"{GOLD}.sustained_classifier")
    except Exception as exc:   # registry is optional; the scores table is the deliverable
        print(f"(model registry skipped: {type(exc).__name__}: {str(exc)[:200]})")

display(importance.head(20))

# COMMAND ----------

# ---------------------------------------------------------------
# 4. Scores table: out-of-fold for labelled stories, final model for live stories, top-3 SHAP drivers
# ---------------------------------------------------------------
scores = pd.concat(oof) if oof else pd.DataFrame(columns=["story_id", "score", "score_type"])
if len(live):
    scores = pd.concat([scores, pd.DataFrame({"story_id": live.story_id.values,
                                              "score": final.predict_proba(live[X_COLS])[:, 1],
                                              "score_type": "live"})])
scored = pdf.merge(scores, on="story_id")
if len(scored):
    sv_all = explainer.shap_values(scored[X_COLS])
    sv_all = sv_all[1] if isinstance(sv_all, list) else sv_all
    top_idx = np.argsort(-sv_all, axis=1)[:, :3]
    scored["top_drivers"] = [", ".join(X_COLS[j] for j in row) for row in top_idx]
out = scored[["story_id", "fold_week", "start_date", "is_us", "event_root_code", "action_country",
              LABEL, "score", "score_type"] + (["top_drivers"] if len(scored) else [])].copy()
for c in ("event_root_code", "action_country"):
    out[c] = out[c].astype(str)
out[LABEL] = out[LABEL].astype("float")
spark.createDataFrame(out).write.mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{GOLD}.sustained_scores")
record_dq(NOTEBOOK, "gold", "M-A", "Stories scored by the sustained-vs-flash model", len(pdf), len(out), "score")
print(f"sustained_scores: {len(out):,} rows "
      f"({(out.score_type == 'out_of_fold').sum():,} out-of-fold, {(out.score_type == 'live').sum():,} live)")
display(spark.sql(f"SELECT * FROM {GOLD}.sustained_scores ORDER BY score DESC LIMIT 20"))