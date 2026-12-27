#!/usr/bin/env python3
"""Evaluate the project's own predictor and anomaly detector on a seeded series.

Usage (from the repository root):
    python scripts/evaluate_models.py

Series: synthetic hourly data (daily seasonality + linear trend + Gaussian
noise), 720 hours, fixed seed. It is not real database traffic.

Predictor: app.ml.enhanced_predictor.EnhancedResourcePredictor. It is trained
on the first 80% of the hours and scored on the last 20% (chronological), and
compared with two baselines: persistence (previous actual value) and a moving
average of the previous 6 actual values.

Anomaly detector: app.ml.anomaly_detector.RealTimeAnomalyDetector. It is
trained on the clean first 80% of cpu_usage and then fed the last 20% in
order. Twelve spikes (+35 points) are injected into the test part; precision,
recall and F1 are computed against those injected labels.

Writes reports/model_evaluation.json.
"""

import json
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402

from app.ml.anomaly_detector import RealTimeAnomalyDetector  # noqa: E402
from app.ml.enhanced_predictor import RANDOM_STATE, EnhancedResourcePredictor  # noqa: E402

HOURS = 720
SPLIT_FRACTION = 0.8
MOVING_AVERAGE_WINDOW = 6
ANOMALY_COUNT = 12
ANOMALY_SPIKE_CPU = 35.0


def generate_raw_series(hours=HOURS, seed=RANDOM_STATE):
    """Return raw hourly rows with the columns that database_metrics provides."""
    rng = np.random.default_rng(seed)
    start = datetime(2026, 1, 1, 0, 0, 0)
    rows = []
    for i in range(hours):
        t = start + timedelta(hours=i)
        hour = t.hour
        day = i // 24
        cpu = 45 + 20 * np.sin(2 * np.pi * (hour - 9) / 24) + 6 * np.sin(2 * np.pi * day / 7) + 0.004 * i
        memory = 55 + 8 * np.sin(2 * np.pi * (hour - 13) / 24) + 0.003 * i
        disk = 40 + 0.02 * i
        connections = 80 + 25 * np.sin(2 * np.pi * (hour - 10) / 24)
        qps = 300 + 100 * np.sin(2 * np.pi * (hour - 11) / 24)
        busy = max(0.0, float(np.sin(2 * np.pi * (hour - 9) / 24)))
        rows.append({
            "timestamp": t,
            "hour_of_day": hour,
            "day_of_week": t.weekday(),
            "day_of_month": t.day,
            "month": t.month,
            "quarter": (t.month - 1) // 3 + 1,
            "is_weekend": 1 if t.weekday() >= 5 else 0,
            "is_business_hours": 1 if 9 <= hour <= 17 else 0,
            "cpu_usage": float(cpu + rng.normal(0, 2.0)),
            "memory_usage": float(memory + rng.normal(0, 1.2)),
            "disk_usage": float(disk + rng.normal(0, 0.2)),
            "connections": int(connections + rng.normal(0, 4)),
            "queries_per_second": float(qps + rng.normal(0, 15)),
            "slow_queries": int(max(0, round(2 + 4 * busy + rng.normal(0, 1.0)))),
        })
    return pd.DataFrame(rows)


def regression_metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_predictor(features, raw, split, targets):
    results = {}
    models_dir = tempfile.mkdtemp(prefix="dboptima_eval_")
    for resource in targets:
        predictor = EnhancedResourcePredictor(models_dir=models_dir)
        train_df = features.iloc[:split]
        test_df = features.iloc[split:]

        # Uses the project's own training code (internal chronological holdout).
        outcome = predictor._train_single_model(resource, train_df)

        # Refit the same estimator on the whole training part, then score test.
        feature_columns = predictor.feature_columns[resource]
        scaler = predictor.scalers[resource]
        model = predictor.models[resource]
        x_train = train_df[feature_columns]
        y_train = train_df[resource]
        scaler.fit(x_train)
        model.fit(scaler.transform(x_train), y_train)
        x_test = test_df[feature_columns]
        y_test = test_df[resource]
        predictions = model.predict(scaler.transform(x_test))

        history = raw[resource].shift(1)
        persistence = history.iloc[split:].to_numpy(dtype=float)
        moving_average = history.rolling(MOVING_AVERAGE_WINDOW, min_periods=1).mean().iloc[split:].to_numpy(dtype=float)

        results[resource] = {
            "model_type": predictor.model_configs[resource]["type"],
            "features_count": len(feature_columns),
            "train_samples": int(len(train_df)),
            "test_samples": int(len(test_df)),
            "internal_holdout_test_r2": float(outcome["test_r2"]),
            "model": regression_metrics(y_test, predictions),
            "persistence_baseline": regression_metrics(y_test, persistence),
            "moving_average_baseline": regression_metrics(y_test, moving_average),
        }
    return results


def evaluate_anomaly_detector(raw, split):
    """Feed the detector the test stream and score its flags on cpu spikes."""
    clean_cpu = raw["cpu_usage"].to_numpy(dtype=float).copy()
    timestamps = list(raw["timestamp"])
    series = clean_cpu.copy()
    injected = sorted(set(np.linspace(split + 10, len(series) - 10, ANOMALY_COUNT).astype(int).tolist()))
    for index in injected:
        series[index] += ANOMALY_SPIKE_CPU

    detector = RealTimeAnomalyDetector()
    # Train on the last part of the clean history.
    train_start = max(0, split - detector.window_size * 4)
    detector.historical_data["cpu_usage"] = [(timestamps[i], float(clean_cpu[i])) for i in range(train_start, split)]
    trained = detector.train_models()

    # Rolling window starts with the most recent clean values only.
    detector.historical_data["cpu_usage"] = [(timestamps[i], float(clean_cpu[i])) for i in range(split - detector.window_size, split)]

    injected_set = set(injected)
    tp = fp = fn = tn = 0
    for index in range(split, len(series)):
        outcome = detector.detect_anomalies({"cpu_usage": float(series[index])})
        flagged = bool(outcome.get("has_anomalies", False))
        truth = index in injected_set
        if flagged and truth:
            tp += 1
        elif flagged and not truth:
            fp += 1
        elif not flagged and truth:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "metric": "cpu_usage",
        "models_trained": trained,
        "train_samples": int(split - train_start),
        "test_samples": int(len(series) - split),
        "injected_anomalies": len(injected),
        "injection": f"+{ANOMALY_SPIKE_CPU:.0f} percentage points on cpu_usage",
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def main():
    raw = generate_raw_series()
    split = int(len(raw) * SPLIT_FRACTION)
    feature_builder = EnhancedResourcePredictor(models_dir=tempfile.mkdtemp(prefix="dboptima_eval_"))
    features = feature_builder.build_features(raw)

    targets = ["cpu_usage", "memory_usage", "disk_usage"]
    predictor_results = evaluate_predictor(features, raw, split, targets)
    anomaly_results = evaluate_anomaly_detector(raw, split)

    report = {
        "command": "python scripts/evaluate_models.py",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": RANDOM_STATE,
        "series": {
            "synthetic": True,
            "hours": HOURS,
            "start": raw["timestamp"].iloc[0].isoformat(),
            "end": raw["timestamp"].iloc[-1].isoformat(),
            "components": "daily seasonality + weekly seasonality + linear trend + Gaussian noise",
            "split": f"chronological: first {int(SPLIT_FRACTION * 100)}% train ({split} rows), last {100 - int(SPLIT_FRACTION * 100)}% test ({len(raw) - split} rows)",
        },
        "predictor": {
            "class": "app.ml.enhanced_predictor.EnhancedResourcePredictor",
            "targets": targets,
            "metrics_columns": ["MAE", "RMSE", "R2"],
            "baselines": [
                "persistence: previous actual value",
                f"moving average: mean of the previous {MOVING_AVERAGE_WINDOW} actual values",
            ],
            "results": predictor_results,
        },
        "anomaly_detector": {
            "class": "app.ml.anomaly_detector.RealTimeAnomalyDetector",
            **anomaly_results,
        },
    }

    report_path = ROOT / "reports" / "model_evaluation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("=" * 92)
    print(f"DBOptima model evaluation on a SYNTHETIC seeded series ({HOURS} hours, seed {RANDOM_STATE})")
    print(report["series"]["split"])
    print("=" * 92)
    header = f"{'target':<14} {'method':<34} {'MAE':>9} {'RMSE':>9} {'R2':>9}"
    print(header)
    print("-" * len(header))
    for target in targets:
        entry = predictor_results[target]
        rows = [
            ("enhanced_predictor", entry["model"]),
            ("persistence", entry["persistence_baseline"]),
            ("moving_average (6)", entry["moving_average_baseline"]),
        ]
        for method, metric in rows:
            print(f"{target:<14} {method:<34} {metric['mae']:>9.3f} {metric['rmse']:>9.3f} {metric['r2']:>9.3f}")
    print("-" * len(header))
    anomaly = report["anomaly_detector"]
    print(
        f"Anomaly detector (cpu_usage): injected={anomaly['injected_anomalies']} "
        f"tp={anomaly['confusion']['tp']} fp={anomaly['confusion']['fp']} "
        f"fn={anomaly['confusion']['fn']} tn={anomaly['confusion']['tn']}"
    )
    print(f"Precision={anomaly['precision']:.3f} Recall={anomaly['recall']:.3f} F1={anomaly['f1']:.3f}")
    print(f"Report written to: {report_path}")


if __name__ == "__main__":
    main()
