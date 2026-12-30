# pipelines/bronze_to_silver.py
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, size, length, current_timestamp
from delta.tables import DeltaTable

from config import PATHS, SPARK_CONFIG

def get_spark():
    return SparkSession.builder \
        .appName("BronzeToSilver") \
        .config("spark.jars.packages",             SPARK_CONFIG["jars_packages"]) \
        .config("spark.sql.extensions",            SPARK_CONFIG["extensions"]) \
        .config("spark.sql.catalog.spark_catalog", SPARK_CONFIG["catalog"]) \
        .getOrCreate()

def run(spark, bronze_path, silver_path):
    df = spark.read.format("delta").load(bronze_path)

    silver = df.filter(
        (col("response").isNotNull()) &
        (col("response") != "") &
        (size(col("contexts")) > 0) &
        (col("latency_ms") < 30000)
    ).withColumn("context_count", size(col("contexts"))) \
     .withColumn("response_length", length(col("response"))) \
     .withColumn("processed_at", current_timestamp())

    if DeltaTable.isDeltaTable(spark, silver_path):
        dt = DeltaTable.forPath(spark, silver_path)
        dt.alias("existing").merge(
            silver.alias("new"),
            "existing.ingestion_id = new.ingestion_id"
        ).whenNotMatchedInsertAll().execute()
    else:
        silver.write.format("delta").save(silver_path)

    print(f"Silver write complete. Records: {silver.count()}")

if __name__ == "__main__":
    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")
    run(spark, PATHS["bronze"], PATHS["silver"])
    spark.stop()
