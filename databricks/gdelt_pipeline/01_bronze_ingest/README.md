# Bronze Ingest

Run the historical download and validation notebooks in gdelt_data. Prepare the verified archives and daily checkpoints, initialize 00_config, then use 10_run_backfill to orchestrate ingestion and downstream processing.

- [00_config.py](00_config.py)
- [01_bronze.py](01_bronze.py)
- [02_historical_raw_download.py](02_historical_raw_download.py)
- [03_historical_raw_validation.py](03_historical_raw_validation.py)
- [10_run_backfill.py](10_run_backfill.py)
