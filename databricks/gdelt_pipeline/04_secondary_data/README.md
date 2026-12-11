# 04 · Secondary Data

[14_secondary_data.py](14_secondary_data.py) connects GDELT news coverage to country-level data from the World Bank and Reporters Without Borders (RSF). We use these data to ask whether crises fade sooner than expected in some country groups and how often the same story receives renewed coverage.

## Inputs

Upload the following four files to `/Volumes/workspace/gdelt_ops/secondary`. Keep each World Bank download as a ZIP with its indicator code in the filename. The notebook reads both the indicator data and the country metadata inside the archive.

| Source | Input | Measure |
|---|---|---|
| World Bank World Development Indicators | `SP.POP.TOTL` | Total population |
| World Bank World Development Indicators | `NY.GDP.PCAP.CD` | GDP per capita in current US dollars |
| World Bank World Development Indicators | `IT.NET.USER.ZS` | Internet users as a percentage of the population |
| RSF World Press Freedom Index 2026 | Original semicolon-delimited CSV | Press freedom score and five component scores |

For each World Bank indicator, the notebook selects the latest available observation through 2025 and records its year. It excludes regional aggregates and uses the metadata to identify each country's region and income group.

## Matching countries to GDELT events

GDELT identifies countries with FIPS codes, while the external sources use ISO-3 codes. For each FIPS code, the notebook takes the most frequent country name from GDELT event locations and converts it to ISO-3. The name “Congo” refers to two countries, so the notebook explicitly maps GDELT `CG` to `COD` and `CF` to `COG`.

The project audit found that **99.64% of event rows** mapped to an ISO-3 country code. The notebook uses left joins to retain episodes with missing country indicators. The mapping rate measures country-code coverage; individual indicators can have additional missing values.

## Run order

1. Import `14_secondary_data` into the same Databricks workspace folder as `00_config`. The notebook uses `%run ./00_config`.
2. Run the main pipeline through the first `09_model_forgotten` run. Notebook 14 reads the Gold tables `forgotten_crises` and `thread_features` as well as GDELT event locations.
3. Run `14_secondary_data`. Its `secondary_dir` widget defaults to the Volume path above. Check the printed list of unmatched countries and the `S-MAP` data-quality result.
4. Rerun `09_model_forgotten` after `country_context` exists to compare the severity-only Cox model with the severity-plus-country-context model. Rerun 14 to refresh the summaries from the latest model output, then run `15_answers_dashboard`.

## Gold outputs

| Table in `gdelt_gold` | Contents |
|---|---|
| `country_fips_iso` | GDELT FIPS-to-ISO-3 mapping and match method |
| `country_context` | One row per GDELT country code with World Bank and RSF indicators |
| `forgotten_crises_ctx` | Crisis episodes joined to country context |
| `forgotten_by_context` | Observed versus expected fade times, summarized by country group |
| `comeback_by_context` | Raw comeback rates and text-matched same-story comeback rates by country group |
| `context_correlations` | Spearman correlations, sample sizes, and p-values for country indicators and coverage outcomes |

A positive *forgotten gap* means coverage faded earlier than the model expected. For example, four expected days minus one observed day gives a gap of three days. Read group averages alongside episode counts, and use the correlations to describe associations rather than infer that country conditions caused a difference in coverage.