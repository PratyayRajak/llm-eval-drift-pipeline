# pipelines/silver_to_gold.py
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import uuid
import datetime
import mlflow
from datasets import Dataset
from pyspark.sql import SparkSession
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from config import PATHS, SPARK_CONFIG, GROQ_API_KEY, GROQ_MODEL, MLFLOW_TRACKING_URI

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

def get_spark():
    os.environ["HADOOP_HOME"]           = "C:\\hadoop"
    os.environ["JAVA_HOME"]             = "C:\\Program Files\\Eclipse Adoptium\\jdk-17.0.18.8-hotspot"
    os.environ["PYSPARK_PYTHON"]        = "C:\\Users\\ASUS\\AppData\\Local\\Programs\\Python\\Python311\\python.exe"
    os.environ["PYSPARK_DRIVER_PYTHON"] = "C:\\Users\\ASUS\\AppData\\Local\\Programs\\Python\\Python311\\python.exe"
    os.environ["PATH"]                  = "C:\\hadoop\\bin;" + os.environ.get("PATH", "")

    return SparkSession.builder \
        .appName("SilverToGold") \
        .config("spark.jars.packages",             SPARK_CONFIG["jars_packages"]) \
        .config("spark.sql.extensions",            SPARK_CONFIG["extensions"]) \
        .config("spark.sql.catalog.spark_catalog", SPARK_CONFIG["catalog"]) \
        .config("spark.hadoop.hadoop.home.dir",    "C:\\hadoop") \
        .getOrCreate()

def get_ragas_llm():
    return LangchainLLMWrapper(ChatGroq(
        model=GROQ_MODEL,
        api_key=GROQ_API_KEY
    ))


def get_ragas_embeddings():
    return LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    )


def run_eval_batch(spark, silver_path, gold_path):
    silver_df = spark.read.format("delta").load(silver_path)

    try:
        gold_df       = spark.read.format("delta").load(gold_path)
        evaluated_ids = gold_df.select("ingestion_id")
        pending       = silver_df.join(evaluated_ids, "ingestion_id", "left_anti")
    except Exception:
        pending = silver_df

    rows = pending.toPandas()

    if rows.empty:
        print("No new records to evaluate.")
        return None

    print(f"Evaluating {len(rows)} records...")

    ragas_data = Dataset.from_dict({
        "question":     rows["prompt"].tolist(),
        "answer":       rows["response"].tolist(),
        "contexts":     rows["contexts"].tolist(),
        "ground_truth": rows["ground_truth"].fillna("").tolist(),
    })

    batch_id  = str(uuid.uuid4())[:8]
    ragas_llm = get_ragas_llm()
    ragas_emb = get_ragas_embeddings()

    with mlflow.start_run(run_name=f"ragas_eval_{batch_id}"):
        result = evaluate(
            ragas_data,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=ragas_llm,
            embeddings=ragas_emb
        )

        scores = result.to_pandas()

        mlflow.log_metrics({
            "mean_faithfulness":      float(scores["faithfulness"].mean()),
            "mean_answer_relevancy":  float(scores["answer_relevancy"].mean()),
            "mean_context_precision": float(scores["context_precision"].mean()),
            "mean_context_recall":    float(scores["context_recall"].mean()),
            "sample_count":           float(len(scores)),
        })
        mlflow.log_param("batch_id",     batch_id)
        mlflow.log_param("pipeline_ids", str(rows["pipeline_id"].unique().tolist()))

        rows["faithfulness"]      = scores["faithfulness"].values
        rows["answer_relevancy"]  = scores["answer_relevancy"].values
        rows["context_precision"] = scores["context_precision"].values
        rows["context_recall"]    = scores["context_recall"].values
        rows["eval_batch_id"]     = batch_id
        rows["eval_timestamp"]    = datetime.datetime.utcnow().isoformat()

        gold_df = spark.createDataFrame(rows)
        gold_df.write.format("delta").mode("append").save(gold_path)

        print(f"\nBatch ID:          {batch_id}")
        print(f"Faithfulness:      {scores['faithfulness'].mean():.3f}")
        print(f"Answer relevancy:  {scores['answer_relevancy'].mean():.3f}")
        print(f"Context precision: {scores['context_precision'].mean():.3f}")
        print(f"Context recall:    {scores['context_recall'].mean():.3f}")

    return result


if __name__ == "__main__":
    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")
    run_eval_batch(spark, PATHS["silver"], PATHS["gold"])
    spark.stop()