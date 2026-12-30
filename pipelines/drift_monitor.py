"""Score diagnostics without network or Spark imports at module load."""
from math import isfinite
from statistics import mean


def check_thresholds(values, min_threshold):
    return bool(values) and mean(values) < min_threshold


def check_downward_trend(values, window=3):
    """Values are ordered oldest first."""
    if window < 2:
        raise ValueError("window must be at least two")
    tail = values[-window:]
    return len(tail) == window and all(a > b for a, b in zip(tail, tail[1:]))


def diagnose(latest, previous, thresholds, max_drop=0.05):
    """Compare to up to five prior runs supplied newest first."""
    alerts = []
    for metric, floor in thresholds.items():
        value = latest.get(metric)
        if value is None or not isfinite(value) or not 0 <= value <= 1:
            alerts.append(f"{metric}: missing or invalid current score")
            continue
        baseline = [run[metric] for run in previous[:5]
                    if run.get(metric) is not None and isfinite(run[metric]) and 0 <= run[metric] <= 1]
        if value < floor:
            alerts.append(f"{metric}: {value:.3f} below {floor:.3f}")
        if baseline and mean(baseline) - value > max_drop + 1e-12:
            alerts.append(f"{metric}: {value:.3f} vs {mean(baseline):.3f} over {len(baseline)} prior runs")
    return alerts


def check_drift_and_alert(webhook_url=None):
    from mlflow.tracking import MlflowClient
    from config import EXPERIMENT, MLFLOW_TRACKING_URI, THRESHOLDS, WEBHOOK_URL

    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        print(f"No experiment named {EXPERIMENT}")
        return []
    runs = client.search_runs(experiment_ids=[experiment.experiment_id],
                              filter_string="attributes.status = 'FINISHED'",
                              order_by=["start_time DESC"], max_results=6)
    if not runs:
        print("No completed runs")
        return []
    alerts = diagnose(runs[0].data.metrics, [r.data.metrics for r in runs[1:]], THRESHOLDS)
    print("\n".join(alerts) if alerts else "No configured threshold or available drift check triggered.")
    destination = WEBHOOK_URL if webhook_url is None else webhook_url
    if alerts and destination:
        import requests
        requests.post(destination, json={"text": "\n".join(alerts)}, timeout=10).raise_for_status()
    return alerts


if __name__ == "__main__":
    check_drift_and_alert()
