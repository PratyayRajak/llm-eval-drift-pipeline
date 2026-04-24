# pipelines/bronze_to_silver.py
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, size, length, current_timestamp
from delta.tables import DeltaTable

BRONZE_PATH = "C:/Users/ASUS/Desktop/llm-eval-drift-pipeline/ingestion/delta/bronze/llm_completions"
SILVER_PATH = "C:/Users/ASUS/Desktop/llm-eval-drift-pipeline/delta/silver/llm_completions"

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
    run(spark, BRONZE_PATH, SILVER_PATH)
    spark.stop()