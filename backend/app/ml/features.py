#!/usr/bin/env python3
"""Leak-free h-step forecast features shared by training, evaluation and serving.

Row ``o`` is the forecast origin. Lag and rolling features use values at
indices ``<= o`` only. Calendar features use the target time ``o + H`` (the
origin timestamp plus the horizon in hours); the target time is known in
advance, so the last stored row can be used as a forecast origin.

Importing this module has no side effects.
"""

import numpy as np
import pandas as pd

TARGETS = ("cpu_usage", "memory_usage", "disk_usage")
METRICS = (
    "cpu_usage",
    "memory_usage",
    "disk_usage",
    "connections",
    "queries_per_second",
    "slow_queries",
)
MOVING_AVERAGE_WINDOW = 6
DAY_HOURS = 24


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


def sorted_frame(raw, interval_minutes=None):
    """Select the metric columns, sort by time and infer the interval."""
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
    """Build the feature frame for one horizon (in hours).

    Row o is the forecast origin. Lag and rolling features use values at
    indices <= o only; calendar features use the target time, the origin
    timestamp plus horizon_hours. The target for row o is raw[target] at index
    o + H (H = horizon in steps), never a feature. The first rows (less than
    24 hours of history) have NaN lag features.
    """
    df, interval = sorted_frame(raw, interval_minutes)
    day_steps = horizon_steps(DAY_HOURS, interval)
    steps = horizon_steps(horizon_hours, interval)
    base = _base_features(df, day_steps)
    target_time = df["timestamp"] + pd.Timedelta(hours=float(horizon_hours))
    calendar = _calendar_features(target_time)
    features = pd.concat([base, calendar], axis=1)
    return features, interval, steps
