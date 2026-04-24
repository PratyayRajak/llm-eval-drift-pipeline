# ingestion/main.py
from fastapi import FastAPI
from pydantic import BaseModel
from pyspark.sql import SparkSession
from pyspark.sql.types import *
import uuid, datetime

app = FastAPI()

spark = None

def get_spark():
    global spark
    if spark is None:
        spark = SparkSession.builder \
            .appName("LLMIngestion") \
            .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.3.0") \
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
            .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
            .getOrCreate()
        spark.sparkContext.setLogLevel("ERROR")
    return spark

BRONZE_PATH = "delta/bronze/llm_completions"

class CompletionLog(BaseModel):
    model_name: str
    prompt: str
    response: str
    contexts: list[str]
    ground_truth: str | None = None
    pipeline_id: str
    latency_ms: int
    token_count: int

@app.post("/log")
def log_completion(payload: CompletionLog):
    s = get_spark()
    row = {
        "ingestion_id": str(uuid.uuid4()),
        "timestamp":    datetime.datetime.utcnow().isoformat(),
        "model_name":   payload.model_name,
        "prompt":       payload.prompt,
        "response":     payload.response,
        "contexts":     payload.contexts,
        "ground_truth": payload.ground_truth or "",
        "pipeline_id":  payload.pipeline_id,
        "latency_ms":   payload.latency_ms,
        "token_count":  payload.token_count,
    }
    df = s.createDataFrame([row])
    df.write.format("delta").mode("append").save(BRONZE_PATH)
    return {"status": "ok", "ingestion_id": row["ingestion_id"]}

@app.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)