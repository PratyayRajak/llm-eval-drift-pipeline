# LLM Eval Drift Pipeline

Starter scaffold for logging LLM interactions, transforming datasets, running batch evaluation, and monitoring quality drift.

## Structure

```text
llm-eval-drift-pipeline/
|-- ingestion/
|   `-- main.py
|-- pipelines/
|   |-- bronze_to_silver.py
|   |-- silver_to_gold.py
|   `-- drift_monitor.py
|-- scheduler.py
|-- notebooks/
|   |-- 01_bronze_to_silver.ipynb
|   |-- 02_silver_to_gold.ipynb
|   `-- 03_drift_monitor.ipynb
|-- tests/
|   `-- test_eval_pipeline.py
|-- docker-compose.yml
`-- README.md
```

## Quick start

1. Start API and MLflow:
   `docker compose up`
2. Run scheduler locally:
   `python scheduler.py`
