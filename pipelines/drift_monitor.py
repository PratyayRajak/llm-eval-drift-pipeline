# pipelines/drift_monitor.py
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import requests
import mlflow
from mlflow.tracking import MlflowClient
from config import THRESHOLDS, WEBHOOK_URL, MLFLOW_TRACKING_URI
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

WEBHOOK_URL = "your-slack-webhook-url-here"  # paste Slack webhook or leave empty for now


def check_drift_and_alert(webhook_url: str = WEBHOOK_URL):
    client     = MlflowClient()

    # Get all experiments and find the right one
    experiments = client.search_experiments()
    if not experiments:
        print("No MLflow experiments found. Run silver_to_gold.py first.")
        return

    # Use the first experiment (Default) if llm_eval_pipeline not found
    experiment = next(
        (e for e in experiments if e.name == "llm_eval_pipeline"),
        experiments[0]  # fallback to Default
    )

    print(f"Checking experiment: {experiment.name}")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=10
    )

    if len(runs) < 1:
        print("No runs found yet.")
        return

    if len(runs) < 2:
        print("Only 1 run found — need at least 2 to detect drift.")
        print("Current scores:")
        for k, v in runs[0].data.metrics.items():
            print(f"  {k}: {v:.3f}")
        return

    latest       = runs[0].data.metrics
    previous_avg = {
        k: sum(r.data.metrics.get(k, 0) for r in runs[1:6]) / min(5, len(runs) - 1)
        for k in THRESHOLDS
    }

    alerts = []
    print("\nDrift check results:")
    for metric, threshold in THRESHOLDS.items():
        current  = latest.get(metric, 1.0)
        baseline = previous_avg.get(metric, 1.0)
        drop     = baseline - current

        print(f"  {metric}: {current:.3f} (threshold: {threshold}, baseline: {baseline:.3f})")

        if current < threshold:
            alerts.append(f"🚨 {metric} = {current:.3f} — BELOW threshold {threshold}")
        elif drop > 0.05:
            alerts.append(f"⚠️ {metric} dropped {drop:.3f} vs 5-run avg ({baseline:.3f} → {current:.3f})")

    if alerts:
        print("\nALERTS TRIGGERED:")
        for a in alerts:
            print(f"  {a}")
        if webhook_url and webhook_url != "your-slack-webhook-url-here":
            requests.post(webhook_url, json={
                "text": "LLM Pipeline Drift Alert\n" + "\n".join(alerts)
            })
            print("Webhook alert sent.")
    else:
        print("\nNo drift detected. All metrics within thresholds.")


if __name__ == "__main__":
    check_drift_and_alert()