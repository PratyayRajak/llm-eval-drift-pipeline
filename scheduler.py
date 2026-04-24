# scheduler.py
import sys, os
sys.path.append(os.path.dirname(__file__))

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.interval import IntervalTrigger
from datetime import datetime

from pipelines import silver_to_gold, bronze_to_silver, drift_monitor
from config import PATHS, WEBHOOK_URL

# Initialize Spark once — reused across all scheduled runs
spark = silver_to_gold.get_spark()
spark.sparkContext.setLogLevel("ERROR")

scheduler = BlockingScheduler()

@scheduler.scheduled_job(
    IntervalTrigger(hours=6),
    id="eval_job",
    next_run_time=datetime.now()  # run immediately on start, then every 6 hours
)
def run_eval():
    print(f"\n[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting eval pipeline...")

    try:
        print("Step 1: Bronze → Silver")
        bronze_to_silver.run(spark, PATHS["bronze"], PATHS["silver"])

        print("Step 2: Silver → Gold (Ragas eval)")
        silver_to_gold.run_eval_batch(spark, PATHS["silver"], PATHS["gold"])

        print("Step 3: Drift check")
        drift_monitor.check_drift_and_alert(WEBHOOK_URL)

        print("Pipeline complete.")

    except Exception as e:
        print(f"Pipeline error: {e}")

if __name__ == "__main__":
    print("Scheduler started. Running every 6 hours.")
    print("Press Ctrl+C to stop.")
    try:
        scheduler.start()
    except KeyboardInterrupt:
        print("Scheduler stopped.")
        spark.stop()