"""Local settings. Keep credentials in the process environment."""
import os
from pathlib import Path

ROOT = Path(os.getenv("EVAL_DATA_ROOT", Path(__file__).resolve().parent / "local-data"))
PATHS = {stage: str(ROOT / stage / "llm_completions") for stage in ("bronze", "silver", "gold")}
SPARK_CONFIG = {
    "jars_packages": "io.delta:delta-spark_2.12:3.3.0",
    "extensions": "io.delta.sql.DeltaSparkSessionExtension",
    "catalog": "org.apache.spark.sql.delta.catalog.DeltaCatalog",
}
GROQ_MODEL = os.getenv("GROQ_MODEL", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT_NAME", "llm_eval_pipeline")
# Illustrative defaults. Calibrate against the intended task before operational use.
THRESHOLDS = {"mean_faithfulness": 0.75, "mean_answer_relevancy": 0.75,
              "mean_context_precision": 0.70, "mean_context_recall": 0.65}
