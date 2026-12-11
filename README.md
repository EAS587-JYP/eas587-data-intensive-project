# The Attention Span of the World

**EAS 587 · Data Intensive Computing · Fall 2026**  
Team JYP: Jake, Yokibha, and Prasansha

What keeps a news story in the headlines? We used five months of GDELT news records to study how coverage builds, fades, and sometimes returns. Throughout this project, *attention* means the volume of news coverage observed in GDELT. Audience size and readership are outside the scope of the data.

[Final presentation](Slide/GDELT_Final_Presentation.pdf) · [Final report](report/final_report.pdf) · [Dashboard figures](dashboard/phase3/) · [Databricks dashboard definition](databricks/gdelt_pipeline/08_dashboard/gdelt_attention.lvdash.json)

## Research questions and findings

| Research question | How we investigated it | What we found |
|---|---|---|
| Can the first three hours of coverage predict whether reporting will continue? | Model A uses LightGBM to predict whether an eligible story receives at least three articles in hours 6–11 of the same UTC day. | The dashboard reports a precision–recall AUC of **0.553**, compared with **0.244** for a rule based on early article count. Among the 5% of stories ranked highest by the model, **74%** met the continued-coverage threshold. |
| Which crises lose coverage sooner than their severity would suggest? | Model B uses a penalized Cox proportional hazards model to estimate time until coverage stays below 10% of its running peak for at least two days. | A concordance index near **0.61** indicates modest ability to rank episodes by time to fade. We flag episodes where coverage faded earlier than the model’s expected median. These are candidates for closer review. |
| When a topic returns, are outlets following the original event? | We compare the text of articles in the later wave with articles from the first wave of the same topic thread. | **29.0%** of US episodes had a renewed peak, and **13.8%** had a text-matched return to the same story. Elsewhere, the rates were **25.3%** and **12.0%**. Among matched returns, the median interval between peaks was **11 days** in both groups. |

## Data and scope

Phase 3 covers **June 15 through November 14, 2026**, inclusive. Each 15-minute interval contributed three GDELT 2.0 archives. The **44,064 ZIP files** contained **70,824,589 records** and occupied **65.8 GB compressed**.

| Source | Role in the analysis |
|---|---|
| GDELT Events | Describes coded actions, actors, and locations. |
| GDELT Mentions | Connects event records to individual news articles. |
| GDELT Global Knowledge Graph (GKG) | Provides document-level themes, tone, and other context. |
| World Bank and Reporters Without Borders (RSF) | Add country-level indicators for the analysis of crisis coverage and renewed attention. |

A **story** groups articles about one occurrence. A **thread** follows a topic across several days and may contain multiple occurrences. This distinction lets us ask whether a later peak represents follow-up reporting on the original event.

The full raw archives and processed Delta tables are stored in Databricks. The files in [data/samples/](data/samples/) are samples from Phase 2. The Phase 3 historical download and validation notebooks are in the Bronze ingest section below.

## Phase 3 implementation

| Stage | What it produces |
|---|---|
| [01 · Bronze ingest](databricks/gdelt_pipeline/01_bronze_ingest/) | Historical download and validation notebooks, pipeline configuration, Bronze tables, and the backfill driver. |
| [02 · Silver cleaning](databricks/gdelt_pipeline/02_silver_clean/) | Cleaned Events, Mentions, and GKG records, article-to-story links, refined story groups, and data-quality checks. |
| [03 · Gold tables](databricks/gdelt_pipeline/03_gold_build/) | Hourly story coverage, multi-day topic threads, and early features for prediction. |
| [04 · Secondary data](databricks/gdelt_pipeline/04_secondary_data/) | Country-level indicators and summaries that connect country context to coverage outcomes. |
| [05 · Modeling](databricks/gdelt_pipeline/05_modeling/) | A LightGBM classifier for sustained reporting and a Cox model for crisis fade time, evaluated across weekly test periods. |
| [06 · AI queries](databricks/gdelt_pipeline/06_ai_query/) | Text-similarity calibration and a sample audit of whether articles grouped into a story describe the same occurrence. |
| [07 · Use cases](databricks/gdelt_pipeline/07_use_cases/) | Summary tables for investigating sustained attention, early-fading crises, and same-story comebacks. |
| [08 · Dashboard and findings](databricks/gdelt_pipeline/08_dashboard/) | The five-page Databricks dashboard definition and the notebook used to export findings. |

## Reproduce the analysis in Databricks

1. **Import the notebooks.** Put the two historical download and validation notebooks from `01_bronze_ingest/data_crawling/` in `Shared/gdelt_data`. Import the 19 pipeline notebooks from the eight repository sections into one workspace folder, `Shared/gdelt_pipeline`, using their original notebook names. This allows relative references such as `%run ./00_config` to resolve.
2. **Prepare the inputs.** Run `02_historical_raw_download` and `03_historical_raw_validation` for the project period. Verify the archives and daily checkpoints. Review the catalog, schemas, and Volume paths in `00_config`. Prepare the three World Bank archives and the RSF CSV for `14_secondary_data`.
3. **Run the backfill.** Run `10_run_backfill` on Databricks Serverless with `start_date=2026-06-15`, `end_date=2026-11-14`, `force_rerun=false`, `run_gold=true`, and `run_models=true`. The driver processes Bronze and Silver in calendar-month chunks before building the quality report, Gold tables, models, and summaries.
4. **Refresh the country-context model and audits.** On the first run, the driver calls `09_model_forgotten` before `14_secondary_data` creates country context. After 14 finishes, rerun 09 to fit the context variant, then rerun 14 to refresh its episode summaries. Run notebooks 11–13 after their inputs exist to calibrate text matching, check assumptions, and audit story groups.
5. **Open the results.** Refresh `15_answers_dashboard` after the final model and audit outputs are available. Import `gdelt_attention.lvdash.json` into Databricks and select a SQL warehouse with access to the project tables. The five dashboard pages cover data quality, attention patterns, sustained coverage, forgotten crises, and comebacks. Run `16_export_findings` to export findings.

## Earlier phases

Phase 2 used a 31-day BigQuery extract covering September 17 through October 17, 2026. After excluding two duplicate CSV copies, we processed 21 files containing **25,738,207 records**. Among event IDs represented in Mentions, **76.47%** appeared in a single mention row. This finding motivated the longer observation window and article-to-story grouping used in Phase 3.

[Research plan](research_plan.md) · [Phase 2 report](report/phase2_report.md) · [Phase 2 figures](dashboard/phase2/) · [Preliminary notebooks](colab%20notebooks/) · [Phase 2 processing code](src/)