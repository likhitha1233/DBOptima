#!/usr/bin/env python3
"""Leak-free h-step forecast evaluation with rolling-origin folds.

Protocol
--------
* The sampling interval is read from the data timestamps (median gap).
* Horizons are 1, 6 and 24 hours, converted to steps with that interval.
* A feature row at forecast origin o uses only values at indices <= o. The
  target is the value at index o + H (H = horizon in steps), so no value at or
  after the target time is used as a feature.
* Folds are chronological blocks of forecast origins. The training window
  expands: each fold trains on every row before its test block.
* Baselines on the same rows: persistence (value at origin), seasonal naive
  (value 24 hours before the target) and moving average (mean of the previous
  6 observations up to the origin).
* Metrics: MAE, RMSE, R2 and MASE (MAE divided by seasonal-naive MAE).
  Results are the mean and standard deviation over folds.

Importing this module has no side effects.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from .enhanced_predictor import RANDOM_STATE, EnhancedResourcePredictor

TARGETS = ("cpu_usage", "memory_usage", "disk_usage")
METRICS = (
    "cpu_usage",
    "memory_usage",
    "disk_usage",
    "connections",
    "queries_per_second",
    "slow_queries",
)
HORIZONS_HOURS = (1, 6, 24)
N_FOLDS = 5
MOVING_AVERAGE_WINDOW = 6
DAY_HOURS = 24

METHODS = {
    "model": "project predictor model (one fit per fold and horizon)",
    "persistence": "value at the forecast origin",
    "seasonal_naive": "value 24 hours before the target time",
    "moving_average": "mean of the previous 6 observations up to the forecast origin",
}
BASELINES = ("persistence", "seasonal_naive", "moving_average")
METRIC_NAMES = ("mae", "rmse", "r2", "mase")


def infer_sampling_interval_minutes(timestamps):
    """Return the median positive gap between timestamps, in minutes."""
    series = pd.to_datetime(pd.Series(timestamps)).sort_values()
    deltas = series.diff().dropna().dt.total_seconds() / 60.0
    deltas = deltas[deltas > 0]
    if deltas.empty:
        raise ValueError("Need at least two timestamps with a positive gap")
    return float(deltas.median())


def horizon_steps(hours, interval_minutes):
    """Convert a horizon in hours to a number of sampling steps (at least 1)."""
    return max(1, int(round(hours * 60.0 / interval_minutes)))


def _sorted_frame(raw, interval_minutes=None):
    required = ["timestamp", *METRICS]
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = raw[required].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    for metric in METRICS:
        df[metric] = df[metric].astype(float)
    df = df.sort_values("timestamp").reset_index(drop=True)
    interval = (
        float(interval_minutes)
        if interval_minutes is not None
        else infer_sampling_interval_minutes(df["timestamp"])
    )
    return df, interval


def _base_features(df, day_steps):
    """Past-only lag and rolling features. Row o uses values at indices <= o."""
    columns = {}
    for metric in METRICS:
        series = df[metric]
        columns[f"{metric}_lag_1"] = series
        columns[f"{metric}_lag_2"] = series.shift(1)
        columns[f"{metric}_lag_day"] = series.shift(day_steps)
        for window in sorted({MOVING_AVERAGE_WINDOW, day_steps}):
            rolled = series.rolling(window=window, min_periods=window)
            columns[f"{metric}_rolling_mean_{window}"] = rolled.mean()
        columns[f"{metric}_rolling_std_{MOVING_AVERAGE_WINDOW}"] = series.rolling(
            window=MOVING_AVERAGE_WINDOW, min_periods=MOVING_AVERAGE_WINDOW
        ).std()
    return pd.DataFrame(columns, index=df.index)


def _calendar_features(timestamps):
    """Sin/cos of hour of day and day of week for the target timestamps."""
    hour = timestamps.dt.hour + timestamps.dt.minute / 60.0
    day_of_week = timestamps.dt.day_of_week.astype(float)
    return pd.DataFrame(
        {
            "target_hour_sin": np.sin(2 * np.pi * hour / 24.0),
            "target_hour_cos": np.cos(2 * np.pi * hour / 24.0),
            "target_day_sin": np.sin(2 * np.pi * day_of_week / 7.0),
            "target_day_cos": np.cos(2 * np.pi * day_of_week / 7.0),
        },
        index=timestamps.index,
    )


def build_features(raw, horizon_hours, interval_minutes=None):
    """Build the feature frame for one horizon.

    Row o is the forecast origin. Lag and rolling features use values at
    indices <= o only; calendar features use the target timestamp o + H.
    The target for row o is raw[target] at index o + H, never a feature.
    """
    df, interval = _sorted_frame(raw, interval_minutes)
    day_steps = horizon_steps(DAY_HOURS, interval)
    steps = horizon_steps(horizon_hours, interval)
    base = _base_features(df, day_steps)
    calendar = _calendar_features(df["timestamp"].shift(-steps))
    features = pd.concat([base, calendar], axis=1)
    return features, interval, steps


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
                "mean": float(np.mean(finite)) if finite.size else None,
                "std": float(np.std(finite)) if finite.size else None,
            }
    return summary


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
    df, interval = _sorted_frame(raw, interval_minutes)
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
    base = _base_features(df, day_steps)
    results = {target: {} for target in TARGETS}
    feature_columns = None

    for hours in horizons_hours:
        horizon_step = steps[hours]
        calendar = _calendar_features(df["timestamp"].shift(-horizon_step))
        features = pd.concat([base, calendar], axis=1)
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
        "random_state": RANDOM_STATE,
        "results": results,
    }
