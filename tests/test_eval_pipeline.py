from pipelines.drift_monitor import check_downward_trend, check_thresholds


def test_check_thresholds_alert_when_average_below_threshold() -> None:
    assert check_thresholds([0.6, 0.7, 0.65], min_threshold=0.8)


def test_check_downward_trend_detects_decline() -> None:
    assert check_downward_trend([0.9, 0.85, 0.8], window=3)
