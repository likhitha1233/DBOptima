"""Predictor and anomaly detector tests on synthetic series (no network)."""

import os
import tempfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from app.ml.anomaly_detector import RealTimeAnomalyDetector
from app.ml.enhanced_predictor import EnhancedResourcePredictor


def make_raw(hours=240, seed=7):
    rng = np.random.default_rng(seed)
    start = datetime(2026, 1, 1)
    rows = []
    for i in range(hours):
        t = start + timedelta(hours=i)
        hour = t.hour
        daily = np.sin(2 * np.pi * (hour - 9) / 24)
        rows.append({
            "timestamp": t,
            "hour_of_day": hour,
            "day_of_week": t.weekday(),
            "day_of_month": t.day,
            "month": t.month,
            "quarter": (t.month - 1) // 3 + 1,
            "is_weekend": 1 if t.weekday() >= 5 else 0,
            "is_business_hours": 1 if 9 <= hour <= 17 else 0,
            "cpu_usage": float(45 + 20 * daily + 0.01 * i + rng.normal(0, 1.5)),
            "memory_usage": float(55 + 8 * daily + 0.005 * i + rng.normal(0, 1.0)),
            "disk_usage": float(40 + 0.02 * i + rng.normal(0, 0.2)),
            "connections": int(80 + 20 * daily + rng.normal(0, 3)),
            "queries_per_second": float(300 + 80 * daily + rng.normal(0, 10)),
            "slow_queries": int(max(0, round(2 + 3 * max(0.0, daily)))),
        })
    return pd.DataFrame(rows)


def make_features():
    predictor = EnhancedResourcePredictor(models_dir=tempfile.mkdtemp(prefix="dboptima_ml_"))
    raw = make_raw()
    return predictor, raw, predictor.build_features(raw)


def test_constructor_has_no_side_effects():
    folder = tempfile.mkdtemp(prefix="dboptima_ml_")
    target = f"{folder}/not_created/models"
    predictor = EnhancedResourcePredictor(models_dir=target)
    assert predictor.training_stats == {}
    assert predictor.models == {}
    assert not os.path.exists(target)


def test_feature_names_exclude_target_and_leaks():
    predictor, _, features = make_features()
    cpu_features = predictor.feature_names_for("cpu_usage", features)
    assert "cpu_usage" not in cpu_features
    assert "cpu_memory_ratio" not in cpu_features
    assert "business_cpu_load" not in cpu_features
    assert "timestamp" not in cpu_features
    assert "cpu_usage_lag_1" in cpu_features


def test_lag_features_use_only_past_rows():
    predictor, raw, _ = make_features()
    changed = raw.copy()
    changed.loc[changed.index[-1], "cpu_usage"] = 999.0
    base_features = predictor.build_features(raw)
    changed_features = predictor.build_features(changed)
    last = base_features.index[-1]
    for column in ("cpu_usage_lag_1", "cpu_usage_lag_2", "cpu_usage_rolling_mean_6", "cpu_usage_rolling_std_6"):
        assert base_features.loc[last, column] == pytest.approx(changed_features.loc[last, column])
    assert base_features.loc[last - 1, "cpu_usage_lag_1"] == pytest.approx(changed_features.loc[last - 1, "cpu_usage_lag_1"])


def test_training_returns_metrics_for_all_targets():
    predictor, _, features = make_features()
    results = predictor.train_enhanced_models(features)
    assert set(results) == {"cpu_usage", "memory_usage", "disk_usage"}
    for result in results.values():
        assert "error" not in result
        assert np.isfinite(result["test_r2"])
        assert result["test_mae"] >= 0
    assert predictor.training_stats["cpu_usage"]["test_samples"] > 0
    assert predictor.get_model_info()["disk_usage"]["model_type"] == "ridge"


def test_training_is_deterministic_with_fixed_seed():
    p1, _, features = make_features()
    p2, _, features2 = make_features()
    r1 = p1.train_enhanced_models(features)
    r2 = p2.train_enhanced_models(features2)
    for target in ("cpu_usage", "memory_usage", "disk_usage"):
        assert r1[target]["test_r2"] == pytest.approx(r2[target]["test_r2"], abs=1e-9)


def test_training_rejects_small_dataset():
    predictor, _, features = make_features()
    with pytest.raises(ValueError):
        predictor.train_enhanced_models(features.iloc[:10])


def test_predict_returns_prediction_results():
    predictor, _, features = make_features()
    predictor.train_enhanced_models(features)
    last_row = features.iloc[-1].to_dict()
    predictions = predictor.predict_with_anomaly_detection(features=last_row)
    assert set(predictions) == {"cpu_usage", "memory_usage", "disk_usage"}
    cpu = predictions["cpu_usage"]
    assert isinstance(cpu.predicted_usage, float)
    assert 0.0 <= cpu.confidence <= 1.0
    assert cpu.trend in ("increasing", "decreasing")
    assert cpu.prediction_horizon == 24


def test_save_and_load_roundtrip():
    folder = tempfile.mkdtemp(prefix="dboptima_ml_")
    predictor = EnhancedResourcePredictor(models_dir=folder)
    raw = make_raw()
    features = predictor.build_features(raw)
    predictor.train_enhanced_models(features)
    predictor.save_all_models()

    reloaded = EnhancedResourcePredictor(models_dir=folder)
    reloaded.ensure_initialized()
    info = reloaded.get_model_info()
    for target in ("cpu_usage", "memory_usage", "disk_usage"):
        assert info[target].get("status") != "not_trained"
        assert info[target]["test_r2"] == pytest.approx(predictor.training_stats[target]["test_r2"])
        assert target in reloaded.feature_columns


def test_anomaly_detector_flags_spike_after_training():
    rng = np.random.default_rng(3)
    detector = RealTimeAnomalyDetector()
    start = datetime(2026, 1, 1)
    detector.historical_data["cpu_usage"] = [
        (start + timedelta(minutes=i), float(50 + rng.normal(0, 1.0))) for i in range(80)
    ]
    assert detector.train_models() is True
    assert detector.models_trained["cpu_usage"] is True

    normal = detector.detect_anomalies({"cpu_usage": 50.2})
    assert normal["has_anomalies"] is False
    spike = detector.detect_anomalies({"cpu_usage": 95.0})
    assert spike["has_anomalies"] is True
    assert any(item["metric"] == "cpu_usage" for item in spike["anomalies"])


def test_anomaly_detector_reports_untrained_state():
    detector = RealTimeAnomalyDetector()
    summary = detector.get_anomaly_summary()
    assert summary["model_status"]["cpu_usage"] is False
    assert summary["recent_anomalies"] == []
