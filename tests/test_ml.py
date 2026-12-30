"""Predictor and anomaly detector tests on synthetic series (no network)."""

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.ml.anomaly_detector import RealTimeAnomalyDetector
from app.ml.enhanced_predictor import EnhancedResourcePredictor
from app.ml.forecast import (
    BASELINES,
    build_features,
    evaluate_forecast,
    horizon_steps,
    infer_sampling_interval_minutes,
    training_slope,
)

ROOT = Path(__file__).resolve().parents[1]
ALL_METHODS = {"model", *BASELINES}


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


def make_predictor(**kwargs):
    return EnhancedResourcePredictor(
        models_dir=tempfile.mkdtemp(prefix="dboptima_ml_"), **kwargs
    )


def test_constructor_has_no_side_effects():
    folder = tempfile.mkdtemp(prefix="dboptima_ml_")
    target = f"{folder}/not_created/models"
    predictor = EnhancedResourcePredictor(models_dir=target)
    assert predictor.training_stats == {}
    assert predictor.models == {}
    assert predictor.horizon_hours == 1.0
    assert not os.path.exists(target)


def test_served_model_uses_evaluation_features_and_model_classes():
    predictor = make_predictor()
    raw = make_raw()
    results = predictor.train_enhanced_models(raw)
    expected_features, _, _ = build_features(raw, predictor.horizon_hours)
    for target in ("cpu_usage", "memory_usage", "disk_usage"):
        assert "error" not in results[target]
        assert predictor.feature_columns[target] == list(expected_features.columns)
        assert predictor.training_stats[target]["horizon_hours"] == 1.0
        assert (
            predictor.training_stats[target]["model_type"]
            == predictor.model_configs[target]["type"]
        )
        for column in predictor.feature_columns[target]:
            assert column not in ("timestamp", "cpu_usage", "memory_usage", "disk_usage")
            assert "_ratio" not in column
    assert len(predictor.feature_columns["cpu_usage"]) == 40


def test_lag_features_use_only_past_rows():
    raw = make_raw()
    changed = raw.copy()
    changed.loc[changed.index[-1], "cpu_usage"] = 999.0
    base, _, _ = build_features(raw, 1)
    changed_features, _, _ = build_features(changed, 1)
    last = base.index[-1]
    # Features at the origin before the changed row do not change.
    for column in (
        "cpu_usage_lag_1",
        "cpu_usage_lag_2",
        "cpu_usage_lag_day",
        "cpu_usage_rolling_mean_6",
        "cpu_usage_rolling_std_6",
    ):
        assert base.loc[last - 1, column] == pytest.approx(changed_features.loc[last - 1, column])
    # At the last origin, lag_1 is the origin value itself and lag_2 is the
    # previous row, so only lag_2 stays the same when the origin value changes.
    assert base.loc[last, "cpu_usage_lag_2"] == pytest.approx(changed_features.loc[last, "cpu_usage_lag_2"])
    assert changed_features.loc[last, "cpu_usage_lag_1"] == pytest.approx(999.0)


def test_sampling_interval_and_horizon_steps():
    raw = make_raw(hours=48)
    assert infer_sampling_interval_minutes(raw["timestamp"]) == 60.0
    assert [horizon_steps(hours, 60.0) for hours in (1, 6, 24)] == [1, 6, 24]
    assert [horizon_steps(hours, 10.0) for hours in (1, 6, 24)] == [6, 36, 144]


@pytest.mark.parametrize("horizon", [1, 6, 24])
def test_features_use_no_future_values(horizon):
    raw = make_raw(hours=240)
    base, _, _ = build_features(raw, horizon)
    cutoff = len(raw) - 60
    changed = raw.copy()
    future = changed.index > cutoff
    for metric in (
        "cpu_usage",
        "memory_usage",
        "disk_usage",
        "connections",
        "queries_per_second",
        "slow_queries",
    ):
        changed.loc[future, metric] = 9999.0
    changed_features, _, _ = build_features(changed, horizon)
    mask = base.index <= cutoff
    pd.testing.assert_frame_equal(base.loc[mask], changed_features.loc[mask])
    for metric in ("cpu_usage", "memory_usage", "disk_usage"):
        assert metric not in base.columns
    # The last row is a usable forecast origin: base lags are complete and the
    # target-time calendar features come from the horizon, not from later rows.
    assert not base.iloc[-1].isna().any()


def test_rolling_origin_forecast_report_has_baselines_and_mase():
    raw = make_raw(hours=300)
    report = evaluate_forecast(raw)
    assert report["sampling_interval_minutes"] == 60.0
    assert report["horizons_hours"] == [1, 6, 24]
    assert report["horizon_steps"] == {"1": 1, "6": 6, "24": 24}
    assert report["n_folds"] >= 5
    assert len(report["feature_columns"]) == 40
    for target in report["targets"]:
        for hours in ("1", "6", "24"):
            entry = report["results"][target][hours]
            assert entry["folds"] == report["n_folds"]
            assert entry["test_rows_per_fold"] == [fold["test_rows"] for fold in report["folds"]]
            assert set(entry["summary"]) == ALL_METHODS
            for method in entry["summary"]:
                for metric in ("mae", "rmse", "r2", "mase"):
                    stat = entry["summary"][method][metric]
                    assert np.isfinite(stat["mean"]), f"{target} {hours} {method} {metric}"
                    assert np.isfinite(stat["std"]), f"{target} {hours} {method} {metric}"
            assert entry["summary"]["seasonal_naive"]["mase"]["mean"] == pytest.approx(1.0)
            fold_values = entry["fold_values"]
            assert set(fold_values) == ALL_METHODS
            for method in ALL_METHODS:
                for metric in ("mae", "rmse", "r2", "mase"):
                    column = fold_values[method][metric]
                    assert len(column) == report["n_folds"]
                    assert all(isinstance(value, (int, float)) for value in column)
            comparison = entry["model_vs_best_baseline"]
            assert comparison["best_baseline"] in BASELINES
            assert comparison["folds"] == report["n_folds"]
            assert 0 <= comparison["mae_wins"] <= report["n_folds"]
            assert comparison["verdict"] in ("beats", "comparable")
            model_mae = np.array(fold_values["model"]["mae"])
            best_mae = np.array(fold_values[comparison["best_baseline"]]["mae"])
            assert comparison["mae_wins"] == int(np.sum(best_mae > model_mae))


def test_drift_baseline_uses_training_window_slope():
    values = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    assert training_slope(values, 4) == pytest.approx(2.0)
    assert training_slope(values, 2) == pytest.approx(2.0)
    assert training_slope(values, 1) == 0.0


def test_training_returns_metrics_for_all_targets():
    predictor = make_predictor()
    raw = make_raw()
    results = predictor.train_enhanced_models(raw)
    assert set(results) == {"cpu_usage", "memory_usage", "disk_usage"}
    for result in results.values():
        assert "error" not in result
        assert np.isfinite(result["test_r2"])
        assert result["test_mae"] >= 0
    assert predictor.training_stats["cpu_usage"]["test_samples"] > 0
    assert predictor.get_model_info()["disk_usage"]["model_type"] == "ridge"


def test_training_is_deterministic_with_fixed_seed():
    p1 = make_predictor()
    p2 = make_predictor()
    r1 = p1.train_enhanced_models(make_raw())
    r2 = p2.train_enhanced_models(make_raw())
    for target in ("cpu_usage", "memory_usage", "disk_usage"):
        assert r1[target]["test_r2"] == pytest.approx(r2[target]["test_r2"], abs=1e-9)


def test_training_rejects_small_dataset():
    predictor = make_predictor()
    raw = make_raw()
    with pytest.raises(ValueError):
        predictor.train_enhanced_models(raw.iloc[:10])


def test_predict_returns_prediction_results():
    predictor = make_predictor()
    raw = make_raw()
    predictor.train_enhanced_models(raw)
    predictions = predictor.predict_with_anomaly_detection(raw=raw)
    assert set(predictions) == {"cpu_usage", "memory_usage", "disk_usage"}
    cpu = predictions["cpu_usage"]
    assert isinstance(cpu.predicted_usage, float)
    assert 0.0 <= cpu.confidence <= 1.0
    assert cpu.trend in ("increasing", "decreasing")
    assert cpu.prediction_horizon == 1


def test_predict_uses_horizon_parameter():
    predictor = make_predictor()
    raw = make_raw(hours=400)
    predictor.train_enhanced_models(raw)
    predictions = predictor.predict_with_anomaly_detection(raw=raw, horizon_hours=6)
    assert set(predictions) == {"cpu_usage", "memory_usage", "disk_usage"}
    for result in predictions.values():
        assert result.prediction_horizon == 6
        assert np.isfinite(result.predicted_usage)


def test_save_and_load_roundtrip():
    folder = tempfile.mkdtemp(prefix="dboptima_ml_")
    predictor = EnhancedResourcePredictor(models_dir=folder)
    raw = make_raw()
    predictor.train_enhanced_models(raw)
    predictor.save_all_models()

    reloaded = EnhancedResourcePredictor(models_dir=folder)
    reloaded.ensure_initialized()
    info = reloaded.get_model_info()
    for target in ("cpu_usage", "memory_usage", "disk_usage"):
        assert info[target].get("status") != "not_trained"
        assert info[target]["test_r2"] == pytest.approx(predictor.training_stats[target]["test_r2"])
        assert target in reloaded.feature_columns
        assert reloaded.training_stats[target]["horizon_hours"] == 1.0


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


def _seed_and_train(folder):
    """Seed a fresh SQLite file and train on it in child processes."""
    folder.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["DB_NAME"] = str(folder / "demo.db")
    env["MODELS_DIR"] = str(folder / "models")
    report = folder / "training_metrics.json"
    for command in (
        [sys.executable, "scripts/seed_demo_data.py", "--reset"],
        [sys.executable, "-m", "app.ml.train", "--report", str(report)],
    ):
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(report.read_text(encoding="utf-8"))


def test_two_seeded_runs_give_identical_training_metrics(tmp_path):
    first = _seed_and_train(tmp_path / "first")
    second = _seed_and_train(tmp_path / "second")
    assert first["rows_loaded"] == second["rows_loaded"] == 1009
    assert first["sampling_interval_minutes"] == second["sampling_interval_minutes"] == 10.0
    assert first["horizon_steps"] == second["horizon_steps"] == {"1": 6, "6": 36, "24": 144}
    assert first["served_model"]["horizon_hours"] == 1.0
    assert first["results"] == second["results"]


def test_training_report_has_baseline_rows(tmp_path):
    report = _seed_and_train(tmp_path)
    assert report["horizons_hours"] == [1, 6, 24]
    assert report["n_folds"] >= 5
    for target in ("cpu_usage", "memory_usage", "disk_usage"):
        for hours in ("1", "6", "24"):
            entry = report["results"][target][hours]
            assert set(entry["summary"]) == ALL_METHODS
            assert entry["folds"] == report["n_folds"]
            for name in ALL_METHODS:
                for metric in ("mae", "rmse", "r2", "mase"):
                    stat = entry["summary"][name][metric]
                    assert np.isfinite(stat["mean"]), f"{target} {hours} {name} {metric}"
                    assert np.isfinite(stat["std"]), f"{target} {hours} {name} {metric}"
                    column = entry["fold_values"][name][metric]
                    assert len(column) == report["n_folds"]
                    assert np.isfinite(np.mean(column))
            assert entry["summary"]["seasonal_naive"]["mase"]["mean"] == pytest.approx(1.0)
            comparison = entry["model_vs_best_baseline"]
            assert set(comparison) == {
                "best_baseline",
                "best_baseline_mean_mae",
                "mae_wins",
                "folds",
                "min_wins",
                "gap_mean",
                "gap_std",
                "verdict",
            }
            assert comparison["verdict"] in ("beats", "comparable")


def test_anomaly_detector_reports_untrained_state():
    detector = RealTimeAnomalyDetector()
    summary = detector.get_anomaly_summary()
    assert summary["model_status"]["cpu_usage"] is False
    assert summary["recent_anomalies"] == []
