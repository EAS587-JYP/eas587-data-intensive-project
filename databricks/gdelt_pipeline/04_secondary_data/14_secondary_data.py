# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 14_secondary_data — country context (World Bank + RSF) joined to GDELT (D27)
# MAGIC
# MAGIC **Question.** Does a crisis fade faster than its severity predicts (the "forgotten gap" from `09`) when it
# MAGIC happens in a poorer, less connected or less press-free country? Do stories there come back less often?
# MAGIC
# MAGIC | Source | Indicator | Why |
# MAGIC | --- | --- | --- |
# MAGIC | World Bank WDI | `SP.POP.TOTL` population | bigger countries may get more sustained coverage |
# MAGIC | World Bank WDI | `NY.GDP.PCAP.CD` GDP per capita (current US$) + income group | economic weight / news-market size |
# MAGIC | World Bank WDI | `IT.NET.USER.ZS` internet users (% of population) | how much local online news GDELT can see |
# MAGIC | RSF World Press Freedom Index 2026 | score 0–100 + 5 sub-indicators | free local press keeps a story alive |
# MAGIC
# MAGIC For each country the **latest available year up to 2025** is used (its year is stored). World Bank
# MAGIC aggregates (regions, income groups) are dropped: only rows with a region in the metadata file are countries.
# MAGIC
# MAGIC **Country codes.** GDELT uses FIPS 10-4 codes (`UP` = Ukraine), the sources use ISO-3 (`UKR`). The mapping is
# MAGIC built from GDELT itself: every event's place name ends with its country name, so for each FIPS code we take the
# MAGIC most common country name and convert it to ISO-3 with `country_converter`. Only the ambiguous name "Congo" is
# MAGIC fixed by code (FIPS `CG` = Kinshasa, `CF` = Brazzaville). Unmatched codes are printed (oceans, disputed areas).
# MAGIC
# MAGIC **Inputs** (upload once to the volume `workspace.gdelt_ops.secondary`): the three World Bank ZIPs as
# MAGIC downloaded, and the RSF CSV (semicolon-separated, Windows-1252, decimal commas).
# MAGIC
# MAGIC **Outputs.** `gdelt_gold.country_fips_iso`, `gdelt_gold.country_context`, `gdelt_gold.forgotten_crises_ctx`,
# MAGIC `gdelt_gold.forgotten_by_context`, `gdelt_gold.comeback_by_context`, `gdelt_gold.context_correlations`.
# MAGIC `09_model_forgotten` uses `country_context` for its second attempt (severity + context).

# COMMAND ----------

# MAGIC %pip install -q country_converter

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

dbutils.widgets.text("start_date", "2026-06-15", "Start date (inclusive)")
dbutils.widgets.text("end_date", "2026-11-14", "End date (inclusive)")
dbutils.widgets.dropdown("force_rerun", "false", ["false", "true"], "Re-run days already marked SUCCESS")
dbutils.widgets.text("secondary_dir", "/Volumes/workspace/gdelt_ops/secondary", "Folder with the World Bank ZIPs and RSF CSV")

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import glob
import io
import logging
import os
import zipfile
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql import Window
from scipy import stats

NOTEBOOK = "14_secondary_data"
SEC = dbutils.widgets.get("secondary_dir").rstrip("/")
LAST_YEAR = COVERAGE_END.year - 1                  # 2025: latest complete year before the GDELT window ends
WB = {"SP.POP.TOTL": "population", "NY.GDP.PCAP.CD": "gdp_pc", "IT.NET.USER.ZS": "internet_pct"}
FIPS_OVERRIDES = {"CG": "COD", "CF": "COG"}        # GDELT names both "Congo"; FIPS CG = Kinshasa, CF = Brazzaville
RSF_CLASSES = [(85, "1 good"), (70, "2 satisfactory"), (55, "3 problematic"), (40, "4 difficult"), (0, "5 very serious")]
started = _utcnow()

if SEC.startswith("/Volumes/"):
    _, _, cat, sch, vol = SEC.split("/")[:5]
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {cat}.{sch}.{vol}")
files = sorted(os.listdir(SEC)) if os.path.isdir(SEC) else []
print(f"{SEC}: {files}")
missing = [code for code in WB if not glob.glob(f"{SEC}/*{code}*.zip")]
assert not missing, f"Upload the World Bank ZIP(s) for {missing} to {SEC} (Catalog > gdelt_ops > Volumes > secondary > Upload)"

# COMMAND ----------

# ---------------------------------------------------------------
# 1. World Bank: latest value per country (<= LAST_YEAR), countries only
# ---------------------------------------------------------------
def read_wb_zip(path):
    with zipfile.ZipFile(path) as z:
        data = [n for n in z.namelist() if n.startswith("API_")][0]
        meta = [n for n in z.namelist() if n.startswith("Metadata_Country")][0]
        d = pd.read_csv(io.BytesIO(z.read(data)), skiprows=4)
        m = pd.read_csv(io.BytesIO(z.read(meta)))
    return d, m


wb, meta = None, None
for code, name in WB.items():
    d, m = read_wb_zip(glob.glob(f"{SEC}/*{code}*.zip")[0])
    years = [c for c in d.columns if c.isdigit() and int(c) <= LAST_YEAR]
    long = d.melt(id_vars=["Country Name", "Country Code"], value_vars=years, var_name="year", value_name=name).dropna()
    long["year"] = long.year.astype(int)
    latest = long.sort_values("year").groupby("Country Code").tail(1).rename(
        columns={"Country Code": "iso3", "Country Name": "wb_name", "year": f"{name}_year"})
    wb = latest if wb is None else wb.merge(latest.drop(columns="wb_name"), on="iso3", how="outer")
    meta = m if meta is None else meta
countries = meta[meta["Region"].notna() & (meta["Region"].astype(str).str.strip() != "")][["Country Code", "Region", "IncomeGroup"]]
countries.columns = ["iso3", "region", "income_group"]
wb = countries.merge(wb, on="iso3", how="left")
print(f"World Bank: {len(wb)} countries; with GDP {wb.gdp_pc.notna().sum()}, internet {wb.internet_pct.notna().sum()}, "
      f"population {wb.population.notna().sum()}")
display(wb.describe())

# COMMAND ----------

# ---------------------------------------------------------------
# 2. RSF World Press Freedom Index (semicolon CSV, Windows-1252, decimal commas)
# ---------------------------------------------------------------
rsf_files = [f for f in glob.glob(f"{SEC}/*.csv")
             if open(f, "rb").read(200).decode("cp1252", "replace").lstrip("﻿").startswith("ISO;")]
assert rsf_files, f"Upload the RSF CSV (first column ISO, separated by ';') to {SEC}"
r = pd.read_csv(rsf_files[0], sep=";", encoding="cp1252", decimal=",")
score_col = [c for c in r.columns if c.startswith("Score ") and "N-1" not in c][0]
rsf = pd.DataFrame({
    "iso3": r["ISO"].str.strip(), "rsf_country": r["Country_EN"].str.strip(),
    "rsf_score": pd.to_numeric(r[score_col], errors="coerce"), "rsf_rank": pd.to_numeric(r["Rank"], errors="coerce"),
    "rsf_political": r["Political Context"], "rsf_economic": r["Economic Context"], "rsf_legal": r["Legal Context"],
    "rsf_social": r["Social Context"], "rsf_safety": r["Safety"], "rsf_zone": r["Zone"],
    "rsf_year": pd.to_numeric(r["Year (N)"], errors="coerce")})
rsf["rsf_class"] = rsf.rsf_score.apply(lambda s: next((c for t, c in RSF_CLASSES if s >= t), None) if pd.notna(s) else None)
print(f"RSF {int(rsf.rsf_year.max())}: {len(rsf)} countries from {os.path.basename(rsf_files[0])} (score column '{score_col}')")
display(rsf.groupby("rsf_class").size().rename("countries").reset_index())

# COMMAND ----------

# ---------------------------------------------------------------
# 3. FIPS (GDELT) -> ISO-3, derived from GDELT's own place names
# ---------------------------------------------------------------
import country_converter as coco
logging.getLogger("country_converter").setLevel(logging.ERROR)

# Last two non-empty parts of the place name, e.g. ["Vietnam", "Republic Of"], ["Kyiv", "Ukraine"]
names = (spark.table(f"{SILVER}.events")
         .where(F.col("action_country").isNotNull() & F.col("action_geo_fullname").isNotNull())
         .withColumn("_parts", F.filter(F.transform(F.split("action_geo_fullname", ","), lambda x: F.trim(x)),
                                        lambda x: x != ""))
         .withColumn("gdelt_name", F.element_at("_parts", -1))
         .withColumn("prev_part", F.when(F.size("_parts") >= 2, F.element_at("_parts", -2)))
         .groupBy("action_country", "gdelt_name", "prev_part").count())
best = (names.withColumn("_r", F.row_number().over(Window.partitionBy("action_country").orderBy(F.desc("count"))))
        .where("_r = 1").select(F.col("action_country").alias("fips"), "gdelt_name", "prev_part",
                                F.col("count").alias("events"))
        .toPandas())


def to_iso3(name):
    if not isinstance(name, str) or not name.strip():
        return None
    x = coco.convert(name, to="ISO3", not_found="NOT_FOUND")
    return x if isinstance(x, str) and len(x) == 3 and x.isupper() else None   # list = ambiguous name


# Try the country name, then "Name, Suffix" ("Bahamas, The"), then the part before it ("Vietnam" in
# "Vietnam, Republic Of"): GDELT writes some country names in "Name, Article" form.
best["iso3"] = [to_iso3(last) or to_iso3(f"{prev}, {last}" if isinstance(prev, str) else None) or to_iso3(prev)
                for last, prev in zip(best.gdelt_name, best.prev_part)]
best["method"] = np.where(best.iso3.notna(), "name", "unmatched")
for f, iso in FIPS_OVERRIDES.items():
    best.loc[best.fips == f, ["iso3", "method"]] = [iso, "override"]
fmap = best.sort_values("events", ascending=False)
spark.createDataFrame(fmap).write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{GOLD}.country_fips_iso")
matched_share = fmap.loc[fmap.iso3.notna(), "events"].sum() / fmap.events.sum()
print(f"FIPS codes: {len(fmap)}; mapped {fmap.iso3.notna().sum()} = {100 * matched_share:.2f}% of events")
print("Unmatched (largest first):")
display(fmap[fmap.iso3.isna()].head(20))
dupes = fmap[fmap.iso3.notna()].groupby("iso3").fips.apply(list)
print("ISO-3 codes reached from several FIPS codes (check these):", dupes[dupes.apply(len) > 1].to_dict())

# COMMAND ----------

# ---------------------------------------------------------------
# 4. gold.country_context: one row per FIPS code
# ---------------------------------------------------------------
ctx = fmap[["fips", "gdelt_name", "iso3", "method"]].merge(wb, on="iso3", how="left").merge(rsf, on="iso3", how="left")
ctx["internet_band"] = pd.cut(ctx.internet_pct, [-1, 50, 75, 90, 101], labels=["<50%", "50-75%", "75-90%", ">=90%"]).astype(str)
ctx.loc[ctx.internet_pct.isna(), "internet_band"] = None
spark.createDataFrame(ctx).write.format("delta").mode("overwrite") \
    .option("overwriteSchema", "true").saveAsTable(f"{GOLD}.country_context")
record_dq(NOTEBOOK, "gold", "S-MAP", "GDELT events whose FIPS country maps to ISO-3", int(fmap.events.sum()),
          int(fmap.loc[fmap.iso3.notna(), "events"].sum()), "map")
display(ctx[["fips", "gdelt_name", "iso3", "income_group", "gdp_pc", "internet_pct", "rsf_score", "rsf_class"]].head(25))

# COMMAND ----------

# ---------------------------------------------------------------
# 5. Forgotten crises vs country context (Q: are poorer / less free countries forgotten faster?)
# ---------------------------------------------------------------
fc = spark.table(f"{GOLD}.forgotten_crises").toPandas()
fcx = fc.merge(ctx.drop(columns=["gdelt_name", "method"]), left_on="action_country", right_on="fips", how="left")
top_cut = fcx.forgotten_gap_days.quantile(0.9)
fcx["top10_forgotten"] = fcx.forgotten_gap_days >= top_cut
spark.createDataFrame(fcx).write.format("delta").mode("overwrite") \
    .option("overwriteSchema", "true").saveAsTable(f"{GOLD}.forgotten_crises_ctx")
matched = fcx.iso3.notna().mean()
print(f"Forgotten-crisis episodes with a country match: {100 * matched:.1f}% of {len(fcx):,}")


def by_group(df, col, dim):
    g = df[df[col].notna()].groupby(col).agg(
        episodes=("episode_id", "count"), mean_gap_days=("forgotten_gap_days", "mean"),
        median_gap_days=("forgotten_gap_days", "median"), mean_actual_days=("actual_days_to_fade", "mean"),
        mean_expected_days=("expected_days_to_fade", "mean"), share_top10_forgotten=("top10_forgotten", "mean")).reset_index()
    return g.rename(columns={col: "group"}).assign(dimension=dim)


tab = pd.concat([by_group(fcx, "income_group", "World Bank income group"),
                 by_group(fcx, "rsf_class", "RSF press-freedom class"),
                 by_group(fcx, "internet_band", "Internet users"),
                 by_group(fcx, "region", "World Bank region")])
tab = tab[["dimension", "group", "episodes", "mean_gap_days", "median_gap_days", "mean_actual_days",
           "mean_expected_days", "share_top10_forgotten"]].round(3)
spark.createDataFrame(tab).write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{GOLD}.forgotten_by_context")
display(tab)

rows = []
fcx["log_gdp_pc"], fcx["log_population"] = np.log(fcx.gdp_pc), np.log(fcx.population)
for x in ["log_gdp_pc", "internet_pct", "rsf_score", "rsf_safety", "log_population"]:
    d = fcx[[x, "forgotten_gap_days"]].dropna()
    rho, p = stats.spearmanr(d[x], d.forgotten_gap_days) if len(d) > 10 else (np.nan, np.nan)
    rows.append(("forgotten_gap_days", x, len(d), float(rho), float(p)))
groups = [g.forgotten_gap_days.values for _, g in fcx.dropna(subset=["income_group"]).groupby("income_group")]
kw = stats.kruskal(*groups) if len(groups) > 1 else None
print(f"Kruskal-Wallis, forgotten gap across income groups: H={kw.statistic:.1f}, p={kw.pvalue:.2g}" if kw else "")

# COMMAND ----------

# ---------------------------------------------------------------
# 6. Comebacks vs country context (Q5/Q7: who regains attention?)
# ---------------------------------------------------------------
tf = (spark.table(f"{GOLD}.thread_features").where("label_comeback IS NOT NULL")
      .select("episode_id", "action_country", "is_us", "label_comeback", "label_comeback_same").toPandas())
tfx = tf.merge(ctx[["fips", "income_group", "rsf_class", "internet_band", "region", "gdp_pc", "internet_pct", "rsf_score"]],
               left_on="action_country", right_on="fips", how="left")


def cb_group(df, col, dim):
    g = df[df[col].notna()].groupby(col).agg(
        episodes=("episode_id", "count"), comeback_rate_raw=("label_comeback", "mean"),
        comeback_rate_same_story=("label_comeback_same", "mean")).reset_index()
    return g.rename(columns={col: "group"}).assign(dimension=dim)


cb = pd.concat([cb_group(tfx, "income_group", "World Bank income group"),
                cb_group(tfx, "rsf_class", "RSF press-freedom class"),
                cb_group(tfx, "internet_band", "Internet users"),
                cb_group(tfx.assign(us=np.where(tfx.is_us == True, "United States", "Elsewhere")), "us", "US vs elsewhere")])
cb = cb[["dimension", "group", "episodes", "comeback_rate_raw", "comeback_rate_same_story"]].round(4)
spark.createDataFrame(cb).write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{GOLD}.comeback_by_context")
display(cb)

tfx["log_gdp_pc"] = np.log(tfx.gdp_pc)
for x in ["log_gdp_pc", "internet_pct", "rsf_score"]:
    d = tfx[[x, "label_comeback_same"]].dropna()
    rho, p = stats.spearmanr(d[x], d.label_comeback_same) if len(d) > 10 else (np.nan, np.nan)
    rows.append(("comeback_same_story", x, len(d), float(rho), float(p)))
corr = pd.DataFrame(rows, columns=["outcome", "context_variable", "n", "spearman_rho", "p_value"])
spark.createDataFrame(corr).write.format("delta").mode("overwrite").option("overwriteSchema", "true") \
    .saveAsTable(f"{GOLD}.context_correlations")
display(corr.round(4))
log_runs([{"notebook": NOTEBOOK, "dataset": "gold", "day": None, "status": "SUCCESS", "started_at": started,
           "rows_written": len(ctx), "message": f"WB<= {LAST_YEAR}, RSF {int(rsf.rsf_year.max())}"}])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Reading the results
# MAGIC * **forgotten_by_context**: a higher `mean_gap_days` / `share_top10_forgotten` in a group = crises there fade
# MAGIC   sooner than their severity predicts. Compare groups with enough episodes (≥ 100).
# MAGIC * **context_correlations**: Spearman ρ < 0 for `log_gdp_pc` / `rsf_score` vs the gap = poorer or less free
# MAGIC   countries are forgotten faster. With thousands of episodes tiny ρ can be "significant": report ρ, not just p.
# MAGIC * **comeback_by_context**: `comeback_rate_same_story` = share of faded episodes that regained attention with the
# MAGIC   same story (D25 text check).
# MAGIC * Next: re-run `09_model_forgotten`; it now also fits **severity + context** (attempt 2) and reports both
# MAGIC   C-indexes in `forgotten_fold_metrics`.