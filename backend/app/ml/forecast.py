#!/usr/bin/env python3
"""Leak-free h-step forecast evaluation with rolling-origin folds.

Protocol
--------
* The sampling interval is read from the data timestamps (median gap).
* Horizons are 1, 6 and 24 hours, converted to steps with that interval.
* A feature row at forecast origin o uses only values at indices <= o
  (app.ml.features.build_features, shared with the served predictor). The
  target is the value at index o + H (H = horizon in steps), so no value at or
  after the target time is used as a feature.
* Folds are chronological blocks of forecast origins. The training window
  expands: each fold trains on every row before its test block.
* Baselines on the same rows: persistence (value at origin), seasonal naive
  (value 24 hours before the target), moving average (mean of the previous
  6 observations up to the origin), drift (value at origin plus the average
  slope of the fold's training window times the horizon steps) and seasonal
  naive + drift (seasonal naive plus the same drift term).
* Metrics: MAE, RMSE, R2 and MASE (MAE divided by seasonal-naive MAE). The
  summary is the mean and standard deviation over folds. Per-fold values are
  stored for every method and metric (arrays of numbers only).
* For each target and horizon the report also gives the model's MAE wins
  against the best baseline (lowest mean MAE per fold): the number of folds
  where the model MAE is lower, the mean and std of the per-fold MAE gap
  (baseline minus model), and a verdict: "beats" only when the model wins in
  at least 4 of 5 folds AND the mean gap is larger than the gap std;
  otherwise "comparable".

Importing this module has no side effects.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from .enhanced_predictor import RANDOM_STATE, EnhancedResourcePredictor
from .features import (
    DAY_HOURS,
    METRICS,
    MOVING_AVERAGE_WINDOW,
    TARGETS,
    build_features,
    horizon_steps,
    infer_sampling_interval_minutes,
    sorted_frame,
)

__all__ = [
    "BASELINES",
    "DAY_HOURS",
    "HORIZONS_HOURS",
    "METRICS",
    "METHOD_LABELS",
    "METHODS",
    "MOVING_AVERAGE_WINDOW",
    "N_FOLDS",
    "RANDOM_STATE",
    "TARGETS",
    "build_features",
    "evaluate_forecast",
    "horizon_steps",
    "infer_sampling_interval_minutes",
    "training_slope",
    "write_report",
]

HORIZONS_HOURS = (1, 6, 24)
N_FOLDS = 5
MIN_WIN_FRACTION = 0.8

METHODS = {
    "model": "project predictor model (one fit per fold and horizon)",
    "persistence": "value at the forecast origin",
    "seasonal_naive": "value 24 hours before the target time",
    "moving_average": "mean of the previous 6 observations up to the forecast origin",
    "drift": "value at the origin plus the average training-window slope times the horizon steps",
    "seasonal_naive_drift": "seasonal naive plus the same drift term",
}
METHOD_LABELS = {
    "model": "model",
    "persistence": "persistence",
    "seasonal_naive": "seasonal naive (24 h earlier)",
    "moving_average": "moving average (6)",
    "drift": "drift (training slope)",
    "seasonal_naive_drift": "seasonal naive + drift",
}
BASELINES = (
    "persistence",
    "seasonal_naive",
    "moving_average",
    "drift",
    "seasonal_naive_drift",
)
METRIC_NAMES = ("mae", "rmse", "r2", "mase")
SUMMARY_DECIMALS = 6
FOLD_DECIMALS = 4


def _compact(value):
    return json.dumps(value, separators=(",", ":"))


def _format_report(value, indent=0):
    """Readable JSON: small values on one line, larger objects split by key."""
    pad = "  " * indent
    compact = _compact(value)
    if isinstance(value, list) or len(compact) <= 400 or not isinstance(value, dict):
        return compact
    if not value:
        return "{}"
    lines = ["{"]
    items = list(value.items())
    for index, (key, item) in enumerate(items):
        comma = "," if index < len(items) - 1 else ""
        lines.append(
            "  " * (indent + 1) + _compact(key) + ": " + _format_report(item, indent + 1) + comma
        )
    lines.append(pad + "}")
    return "\n".join(lines)


def write_report(report, path):
    """Write a readable JSON report (long numeric arrays stay on one line)."""
    Path(path).write_text(_format_report(report) + "\n", encoding="utf-8")


def training_slope(values, train_end):
    """Average slope per step over the training window values[:train_end]."""
    if train_end < 2:
        return 0.0
    return float((values[train_end - 1] - values[0]) / (train_end - 1))


def _fold_metrics(y_true, y_pred, seasonal_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    if len(y_true) >= 2 and float(np.var(y_true)) > 0.0:
        r2 = float(r2_score(y_true, y_pred))
    else:
        r2 = float("nan")
    seasonal_mae = float(mean_absolute_error(y_true, seasonal_pred))
    mase = mae / seasonal_mae if seasonal_mae > 0.0 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2, "mase": mase}


def _summarize(folds):
    summary = {}
    for method in ("model", *BASELINES):
        summary[method] = {}
        for metric in METRIC_NAMES:
            values = np.array(
                [fold["methods"][method][metric] for fold in folds], dtype=float
            )
            finite = values[np.isfinite(values)]
            summary[method][metric] = {
                "mean": round(float(np.mean(finite)), SUMMARY_DECIMALS) if finite.size else None,
                "std": round(float(np.std(finite)), SUMMARY_DECIMALS) if finite.size else None,
            }
    return summary


def _fold_values(folds):
    """Per-fold numbers only: method -> metric -> [value per fold]."""
    values = {}
    for method in ("model", *BASELINES):
        values[method] = {}
        for metric in METRIC_NAMES:
            column = []
            for fold in folds:
                value = fold["methods"][method][metric]
                column.append(round(float(value), FOLD_DECIMALS) if np.isfinite(value) else None)
            values[method][metric] = column
    return values


def _model_vs_best_baseline(folds, n_folds):
    """MAE comparison of the model with the best baseline (lowest mean MAE)."""
    mean_mae = {
        method: float(np.mean([fold["methods"][method]["mae"] for fold in folds]))
        for method in BASELINES
    }
    best = min(BASELINES, key=lambda method: mean_mae[method])
    model_mae = np.array([fold["methods"]["model"]["mae"] for fold in folds], dtype=float)
    best_mae = np.array([fold["methods"][best]["mae"] for fold in folds], dtype=float)
    gaps = best_mae - model_mae
    wins = int(np.sum(gaps > 0.0))
    gap_mean = float(np.mean(gaps))
    gap_std = float(np.std(gaps))
    min_wins = int(np.ceil(MIN_WIN_FRACTION * n_folds))
    verdict = "beats" if wins >= min_wins and gap_mean > gap_std else "comparable"
    return {
        "best_baseline": best,
        "best_baseline_mean_mae": round(mean_mae[best], SUMMARY_DECIMALS),
        "mae_wins": wins,
        "folds": int(n_folds),
        "min_wins": min_wins,
        "gap_mean": round(gap_mean, SUMMARY_DECIMALS),
        "gap_std": round(gap_std, SUMMARY_DECIMALS),
        "verdict": verdict,
    }


def evaluate_forecast(
    raw,
    horizons_hours=HORIZONS_HOURS,
    n_folds=N_FOLDS,
    interval_minutes=None,
):
    """Run the rolling-origin evaluation on a raw metric frame.

    Returns a report dict. The same frame, options and seed give the same
    numbers on every run.
    """
    df, interval = sorted_frame(raw, interval_minutes)
    n_rows = len(df)
    horizons_hours = tuple(horizons_hours)
    day_steps = horizon_steps(DAY_HOURS, interval)
    steps = {hours: horizon_steps(hours, interval) for hours in horizons_hours}
    max_steps = max(steps.values())
    min_origin = day_steps

    test_start = max(min_origin + 10, int(n_rows * 0.5))
    test_end = n_rows - max_steps
    if test_end - test_start < 2 * n_folds:
        test_start = max(min_origin + 10, test_end - 2 * n_folds)
    if test_end - test_start < n_folds:
        raise ValueError(
            f"Not enough rows ({n_rows}) for {n_folds} rolling-origin folds"
        )
    edges = [int(round(value)) for value in np.linspace(test_start, test_end, n_folds + 1)]
    if any(edges[i + 1] <= edges[i] for i in range(n_folds)):
        raise ValueError("Fold blocks are empty; use more rows or fewer folds")

    folds = [
        {
            "fold": index + 1,
            "test_origin_start": edges[index],
            "test_origin_end": edges[index + 1] - 1,
            "test_rows": edges[index + 1] - edges[index],
        }
        for index in range(n_folds)
    ]

    template = EnhancedResourcePredictor()
    results = {target: {} for target in TARGETS}
    feature_columns = None

    for hours in horizons_hours:
        horizon_step = steps[hours]
        features, _, _ = build_features(df, hours, interval)
        feature_columns = list(features.columns)
        valid = features.notna().all(axis=1).to_numpy()

        for target in TARGETS:
            values = df[target].to_numpy(dtype=float)
            moving_average = (
                df[target]
                .rolling(window=MOVING_AVERAGE_WINDOW, min_periods=MOVING_AVERAGE_WINDOW)
                .mean()
                .to_numpy()
            )
            fold_rows = []
            for fold in folds:
                train_end = fold["test_origin_start"]
                train_origins = np.arange(min_origin, train_end - horizon_step)
                train_origins = train_origins[valid[train_origins]]
                test_origins = np.arange(fold["test_origin_start"], fold["test_origin_end"] + 1)
                test_origins = test_origins[valid[test_origins]]
                if len(train_origins) < 10 or len(test_origins) < 2:
                    raise ValueError(
                        f"Fold {fold['fold']} for {target} at {hours}h has too few rows"
                    )

                x_train = features.iloc[train_origins].to_numpy(dtype=float)
                y_train = values[train_origins + horizon_step]
                x_test = features.iloc[test_origins].to_numpy(dtype=float)
                y_test = values[test_origins + horizon_step]
                seasonal = values[test_origins + horizon_step - day_steps]
                persistence = values[test_origins]
                moving = moving_average[test_origins]
                drift_term = horizon_step * training_slope(values, train_end)
                drift = persistence + drift_term
                seasonal_drift = seasonal + drift_term

                scaler = StandardScaler()
                x_train_scaled = scaler.fit_transform(x_train)
                x_test_scaled = scaler.transform(x_test)
                model = template._new_model(template.model_configs[target])
                model.fit(x_train_scaled, y_train)
                predicted = model.predict(x_test_scaled)

                methods = {
                    "model": _fold_metrics(y_test, predicted, seasonal),
                    "persistence": _fold_metrics(y_test, persistence, seasonal),
                    "seasonal_naive": _fold_metrics(y_test, seasonal, seasonal),
                    "moving_average": _fold_metrics(y_test, moving, seasonal),
                    "drift": _fold_metrics(y_test, drift, seasonal),
                    "seasonal_naive_drift": _fold_metrics(y_test, seasonal_drift, seasonal),
                }
                fold_rows.append(
                    {
                        "fold": fold["fold"],
                        "train_rows": int(len(train_origins)),
                        "test_rows": int(len(test_origins)),
                        "methods": methods,
                    }
                )

            results[target][str(hours)] = {
                "model_type": template.model_configs[target]["type"],
                "features_count": len(feature_columns),
                "folds": n_folds,
                "test_rows_per_fold": [int(fold["test_rows"]) for fold in folds],
                "summary": _summarize(fold_rows),
                "fold_values": _fold_values(fold_rows),
                "model_vs_best_baseline": _model_vs_best_baseline(fold_rows, n_folds),
            }

    return {
        "sampling_interval_minutes": interval,
        "steps_per_hour": 60.0 / interval,
        "horizons_hours": list(horizons_hours),
        "horizon_steps": {str(hours): steps[hours] for hours in horizons_hours},
        "n_folds": n_folds,
        "folds": folds,
        "feature_columns": feature_columns,
        "targets": list(TARGETS),
        "methods": dict(METHODS),
        "baselines": list(BASELINES),
        "model_vs_best_baseline_rule": (
            "verdict is 'beats' only when mae_wins >= min_wins and gap_mean > gap_std; "
            "otherwise 'comparable'"
        ),
        "random_state": RANDOM_STATE,
        "results": results,
    }
