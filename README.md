# LLM evaluation and drift monitoring

This research prototype logs completions with FastAPI, filters them in Spark and Delta Lake, evaluates batches with Ragas and checks recent MLflow scores. It has no measured production reliability or alert delivery guarantee.

## Offline checks

Run from the repository root. The drift calculations use only the Python standard library.

~~~sh
python -m unittest discover -s tests -p test_drift_scores.py
python -m pytest tests
~~~

The monitor compares the latest finished run with up to five preceding runs in one named experiment. A drop greater than 0.05 or a score below its configured minimum triggers an alert. Missing history is excluded per metric. Missing current values generate a data-quality alert. The first run can trigger a floor alert. These are operational rules, not significance tests.

## Optional integration

Use Python 3.11 with Java, Spark 3.5, Delta Spark 3.3, FastAPI, Uvicorn, APScheduler 3, Pandas, PyArrow, MLflow, Ragas, Datasets, LangChain Community, LangChain Groq, sentence-transformers and requests. The full stack has not been validated together here.

1. Start MLflow with `docker compose up mlflow`. Run the ingestion API locally with `python -m uvicorn ingestion.main:app`. The compose API image alone lacks the JVM and Spark dependencies.
2. Use synthetic or authorized inputs at POST /log. Evaluation sends prompts, answers, contexts and references to a remote judge. Keep credentials outside Git. Set GROQ_MODEL and GROQ_API_KEY for that step.
3. Run `python scheduler.py` to process batches immediately and every six hours. Run `python -m pipelines.drift_monitor` to check existing scores. Webhook delivery is off unless WEBHOOK_URL is set.

See [config.py](config.py) for paths, experiment name and illustrative floors. New runs default to local-data instead of the legacy sample directories. Use a separate experiment for each fixed model, judge and dataset distribution. Scores aggregate over the current batch, so a change in task mix can mimic drift.
