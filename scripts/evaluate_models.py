#!/usr/bin/env python3
"""Evaluate the project's forecast protocol and anomaly detector on a seeded series.

Usage (from the repository root):
    python scripts/evaluate_models.py

Series: synthetic hourly data (daily seasonality + weekly seasonality + linear
trend + Gaussian noise), 720 hours, fixed seed. It is not real database traffic.

Forecast: the same rolling-origin protocol as `python -m app.ml.train`
(app.ml.forecast). The sampling interval is read from the timestamps (60 min),
so the 1, 6 and 24 hour horizons are 1, 6 and 24 steps. Folds are
chronological blocks with an expanding training window; features use past
values only (app.ml.features). Models and baselines are scored on the same
rows, with MASE against seasonal naive. Baselines are persistence, seasonal
naive, moving average, drift and seasonal naive + drift. Results are mean and
std over folds, plus the per-fold values and the model's MAE wins against the
best baseline.

Anomaly detector: app.ml.anomaly_detector.RealTimeAnomalyDetector. It is
trained on the clean first 80% of cpu_usage and then fed the last 20% in
order. Twelve spikes (+35 points) are injected into the test part; precision,
recall and F1 are computed against those injected labels. This evaluation is
unchanged from the earlier version.

Writes reports/model_evaluation.json.
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.ml.anomaly_detector import RealTimeAnomalyDetector  # noqa: E402
from app.ml.enhanced_predictor import RANDOM_STATE  # noqa: E402
from app.ml.forecast import BASELINES, METHOD_LABELS, evaluate_forecast, write_report  # noqa: E402

HOURS = 720
SPLIT_FRACTION = 0.8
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


def _cell(stat):
    if stat["mean"] is None or stat["std"] is None:
        return "-"
    return f"{stat['mean']:.3f} ± {stat['std']:.3f}"


def main():
    raw = generate_raw_series()
    split = int(len(raw) * SPLIT_FRACTION)
    forecast = evaluate_forecast(raw)
    anomaly_results = evaluate_anomaly_detector(raw, split)

    report = {
        "command": "python scripts/evaluate_models.py",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": RANDOM_STATE,
        "series": {
            "synthetic": True,
            "hours": HOURS,
            "sampling_interval_minutes": forecast["sampling_interval_minutes"],
            "start": raw["timestamp"].iloc[0].isoformat(),
            "end": raw["timestamp"].iloc[-1].isoformat(),
            "components": "daily seasonality + weekly seasonality + linear trend + Gaussian noise",
            "anomaly_split": f"chronological: first {int(SPLIT_FRACTION * 100)}% train ({split} rows), last {100 - int(SPLIT_FRACTION * 100)}% test ({len(raw) - split} rows)",
        },
        "forecast": forecast,
        "anomaly_detector": {
            "class": "app.ml.anomaly_detector.RealTimeAnomalyDetector",
            **anomaly_results,
        },
    }

    report_path = ROOT / "reports" / "model_evaluation.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(report, report_path)

    print("=" * 100)
    print(f"DBOptima evaluation on a SYNTHETIC seeded series ({HOURS} hours, seed {RANDOM_STATE})")
    print(
        f"Sampling interval: {forecast['sampling_interval_minutes']:g} min   "
        f"Horizons: {forecast['horizons_hours']} hours -> steps {forecast['horizon_steps']}   "
        f"Folds: {forecast['n_folds']}"
    )
    print("Metrics are mean ± std over folds. MASE = MAE / seasonal-naive MAE.")
    print("=" * 100)
    for hours in forecast["horizons_hours"]:
        print("-" * 100)
        print(f"Horizon {hours} hour(s)")
        header = f"{'target':<14} {'method':<32} {'MAE':>17} {'RMSE':>17} {'R2':>17} {'MASE':>17}"
        print(header)
        for target in forecast["targets"]:
            entry = forecast["results"][target][str(hours)]
            rows = [(f"model ({entry['model_type']})", "model")]
            rows += [(METHOD_LABELS[method], method) for method in BASELINES]
            for label, method in rows:
                summary = entry["summary"][method]
                print(
                    f"{target:<14} {label:<32} {_cell(summary['mae']):>17} "
                    f"{_cell(summary['rmse']):>17} {_cell(summary['r2']):>17} "
                    f"{_cell(summary['mase']):>17}"
                )
            comparison = entry["model_vs_best_baseline"]
            print(
                f"{target:<14} MAE wins vs best baseline ({comparison['best_baseline']}): "
                f"{comparison['mae_wins']}/{comparison['folds']} folds, gap "
                f"{comparison['gap_mean']:+.3f} ± {comparison['gap_std']:.3f} -> "
                f"{comparison['verdict']}"
            )
    print("-" * 100)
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
