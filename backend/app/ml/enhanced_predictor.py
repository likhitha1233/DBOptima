#!/usr/bin/env python3
"""
Enhanced ML Predictor with Large Dataset Support and Anomaly Integration

This is the served model. It uses the same leak-free feature module as the
forecast evaluation (app.ml.features.build_features) and the same model
classes/settings (_new_model with model_configs). The horizon in hours is a
parameter (default 1). Importing this module has no side effects. Models are
loaded or trained only when ensure_initialized() is called (server startup or
first use).
"""

import os
import logging
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Optional, Any
from pathlib import Path
from dataclasses import dataclass
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
from sqlalchemy import text
from ..core.database import SessionLocal
from .anomaly_detector import anomaly_detector
from .features import build_features, sorted_frame

logger = logging.getLogger(__name__)

RANDOM_STATE = 42


def _to_datetime(value: Any) -> datetime:
    """Convert a database timestamp (datetime or ISO string) to datetime."""
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value).replace('Z', '+00:00'))


@dataclass
class PredictionResult:
    """Enhanced prediction result with anomaly integration"""
    predicted_usage: float
    confidence: float
    trend: str
    anomaly_detected: bool
    anomaly_info: Optional[Dict]
    feature_importance: Dict[str, float]
    prediction_horizon: int
    model_version: str
    training_samples: int


class EnhancedResourcePredictor:
    """ML predictor with lag features, chronological holdout and model versioning"""

    def __init__(self, models_dir: Optional[str] = None, horizon_hours: float = 1.0):
        self.models_dir = Path(models_dir or os.environ.get("MODELS_DIR", "models"))
        self.horizon_hours = float(horizon_hours)
        self.trained_horizon = None
        self.models = {}
        self.feature_columns = {}
        self.scalers = {}
        self.training_stats = {}
        self.model_versions = {}
        self.min_training_samples = 50
        self.prediction_timeout = 2.0  # seconds
        self.model_ready = False
        self.current_model_version = 0
        self.last_trained = None
        self._initialized = False
        # Models fitted on demand for a horizon other than the default one.
        self._other_horizons: Dict[float, Dict[str, Any]] = {}

        # Model configurations (fixed random_state for reproducible results)
        self.model_configs = {
            'cpu_usage': {
                'type': 'gradient_boosting',
                'n_estimators': 200,
                'max_depth': 8,
                'learning_rate': 0.1,
                'subsample': 0.8
            },
            'memory_usage': {
                'type': 'random_forest',
                'n_estimators': 150,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2
            },
            'disk_usage': {
                'type': 'ridge',
                'alpha': 1.0,
                'solver': 'auto'
            }
        }
        self.target_columns = ['cpu_usage', 'memory_usage', 'disk_usage']
        logger.info("EnhancedResourcePredictor created (not initialized yet)")

    def ensure_initialized(self) -> None:
        """Create the models folder, load saved models and train if needed.

        Safe to call many times. Never runs at import time.
        """
        if self._initialized:
            return
        self._initialized = True
        try:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            self._initialize_enhanced_models()
            self.current_model_version = self._get_latest_model_version()
            self._load_existing_models()
            if self.training_stats:
                self.last_trained = self._get_last_training_time()
            else:
                self.last_trained = datetime.now() - timedelta(hours=25)
            self._ensure_models_trained()
        except Exception as e:
            logger.error(f"Predictor initialization failed: {e}")

    def _initialize_enhanced_models(self):
        """Initialize enhanced ML models"""
        for resource in self.target_columns:
            config = self.model_configs[resource]
            if resource not in self.models:
                self.models[resource] = self._new_model(config)
            if resource not in self.scalers:
                self.scalers[resource] = StandardScaler()

    def _new_model(self, config: Dict[str, Any]):
        """Build an unfitted estimator from a config entry."""
        if config['type'] == 'gradient_boosting':
            return GradientBoostingRegressor(
                n_estimators=config['n_estimators'],
                max_depth=config['max_depth'],
                learning_rate=config['learning_rate'],
                subsample=config['subsample'],
                random_state=RANDOM_STATE
            )
        if config['type'] == 'random_forest':
            return RandomForestRegressor(
                n_estimators=config['n_estimators'],
                max_depth=config['max_depth'],
                min_samples_split=config['min_samples_split'],
                min_samples_leaf=config['min_samples_leaf'],
                random_state=RANDOM_STATE,
                n_jobs=1  # single thread: identical results on every run
            )
        if config['type'] == 'ridge':
            return Ridge(alpha=config['alpha'], solver=config['solver'])
        return LinearRegression()

    def load_large_training_dataset(self, days_back: int = 30) -> pd.DataFrame:
        """Load training dataset from database_metrics, ordered by time.

        The window ends at the newest stored row, not at the wall clock, so the
        same database gives the same training rows on any day.
        """
        try:
            with SessionLocal() as db:
                latest = db.execute(text("SELECT MAX(timestamp) FROM database_metrics")).scalar()
                if latest is None:
                    raise ValueError("database_metrics is empty")
                cutoff_time = _to_datetime(latest) - timedelta(days=days_back)
                metrics_query = text("""
                    SELECT
                        timestamp,
                        cpu_usage,
                        memory_usage,
                        disk_usage,
                        connections,
                        queries_per_second,
                        slow_queries
                    FROM database_metrics
                    WHERE timestamp > :cutoff_time
                    ORDER BY timestamp ASC
                """)
                results = db.execute(
                    metrics_query,
                    {"cutoff_time": cutoff_time.strftime("%Y-%m-%d %H:%M:%S")},
                ).fetchall()

                if len(results) < self.min_training_samples:
                    logger.warning(f"Insufficient training data: {len(results)} samples (need {self.min_training_samples})")
                    raise ValueError(f"Insufficient training data: {len(results)} samples (minimum {self.min_training_samples} required)")

                data = []
                for row in results:
                    timestamp = _to_datetime(row[0])
                    data.append({
                        'timestamp': timestamp,
                        'hour_of_day': timestamp.hour,
                        'day_of_week': timestamp.weekday(),
                        'day_of_month': timestamp.day,
                        'month': timestamp.month,
                        'quarter': (timestamp.month - 1) // 3 + 1,
                        'is_weekend': 1 if timestamp.weekday() >= 5 else 0,
                        'is_business_hours': 1 if 9 <= timestamp.hour <= 17 else 0,
                        'cpu_usage': float(row[1]) if row[1] is not None else 0.0,
                        'memory_usage': float(row[2]) if row[2] is not None else 0.0,
                        'disk_usage': float(row[3]) if row[3] is not None else 0.0,
                        'connections': int(row[4]) if row[4] is not None else 0,
                        'queries_per_second': float(row[5]) if row[5] is not None else 0.0,
                        'slow_queries': int(row[6]) if row[6] is not None else 0
                    })

                return pd.DataFrame(data)
        except Exception as e:
            logger.error(f"Failed to load training dataset: {e}")
            return pd.DataFrame()

    def _fit_horizon(self, raw: pd.DataFrame, horizon: float):
        """Fit one model per target for a horizon (hours) on the leak-free features."""
        features, interval, steps = build_features(raw, horizon)
        df, _ = sorted_frame(raw, interval)
        n_rows = len(df)
        valid = features.notna().all(axis=1).to_numpy()
        origins = np.flatnonzero(valid & (np.arange(n_rows) + steps < n_rows))
        if len(origins) < self.min_training_samples:
            raise ValueError(
                f"Insufficient valid samples for a {horizon:g}-hour horizon: "
                f"{len(origins)} (need {self.min_training_samples})"
            )
        feature_columns = list(features.columns)
        X = features.iloc[origins].to_numpy(dtype=float)
        # Chronological split: first 80% train, last 20% test. No shuffling.
        split_idx = int(len(X) * 0.8)
        x_train, x_test = X[:split_idx], X[split_idx:]

        fitted = {"models": {}, "scalers": {}, "feature_columns": {}, "training_stats": {}}
        results: Dict[str, Any] = {}
        for resource in self.target_columns:
            if resource not in df.columns:
                logger.warning(f"Target {resource} not found in dataset")
                continue
            try:
                y = df[resource].to_numpy(dtype=float)[origins + steps]
                y_train, y_test = y[:split_idx], y[split_idx:]

                scaler = StandardScaler()
                x_train_scaled = scaler.fit_transform(x_train)
                x_test_scaled = scaler.transform(x_test)
                model = self._new_model(self.model_configs[resource])
                model.fit(x_train_scaled, y_train)
                y_train_pred = model.predict(x_train_scaled)
                y_test_pred = model.predict(x_test_scaled)

                train_r2 = r2_score(y_train, y_train_pred)
                test_r2 = r2_score(y_test, y_test_pred)
                train_mae = mean_absolute_error(y_train, y_train_pred)
                test_mae = mean_absolute_error(y_test, y_test_pred)
                train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
                test_rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))

                feature_importance = {}
                if hasattr(model, 'feature_importances_'):
                    importance = model.feature_importances_
                    feature_importance = {k: float(v) for k, v in zip(feature_columns, importance)}

                stats = {
                    'train_r2': float(train_r2),
                    'test_r2': float(test_r2),
                    'train_mae': float(train_mae),
                    'test_mae': float(test_mae),
                    'train_rmse': train_rmse,
                    'test_rmse': test_rmse,
                    'samples_used': int(len(x_train)),
                    'test_samples': int(len(x_test)),
                    'features_used': feature_columns,
                    'horizon_hours': float(horizon),
                    'trained_at': datetime.now().isoformat(),
                    'model_type': self.model_configs[resource]['type'],
                    'feature_importance': feature_importance
                }
                fitted["models"][resource] = model
                fitted["scalers"][resource] = scaler
                fitted["feature_columns"][resource] = feature_columns
                fitted["training_stats"][resource] = stats
                results[resource] = {
                    'train_r2': float(train_r2),
                    'test_r2': float(test_r2),
                    'train_mae': float(train_mae),
                    'test_mae': float(test_mae),
                    'train_rmse': train_rmse,
                    'test_rmse': test_rmse,
                    'feature_importance': feature_importance
                }
                logger.info(f"Trained {resource} model for {horizon:g}h: R2={test_r2:.3f}")
            except Exception as e:
                logger.error(f"Failed to train {resource} model: {e}")
                results[resource] = {'error': str(e)}
        return results, fitted

    def train_enhanced_models(self, raw: pd.DataFrame, horizon_hours: Optional[float] = None) -> Dict[str, Any]:
        """Train all target models on raw database_metrics rows.

        Features come from app.ml.features.build_features with the given
        horizon in hours (default: self.horizon_hours) and the models are the
        same classes and settings used by the forecast evaluation.
        """
        horizon = self.horizon_hours if horizon_hours is None else float(horizon_hours)
        if len(raw) < self.min_training_samples:
            raise ValueError(
                f"Insufficient data: {len(raw)} samples (need {self.min_training_samples})"
            )
        if 'timestamp' in raw.columns:
            raw = raw.sort_values('timestamp').reset_index(drop=True)
        results, fitted = self._fit_horizon(raw, horizon)
        if fitted["training_stats"]:
            if horizon == self.horizon_hours:
                self.models = fitted["models"]
                self.scalers = fitted["scalers"]
                self.feature_columns = fitted["feature_columns"]
                self.training_stats = fitted["training_stats"]
                self.trained_horizon = horizon
                self.model_ready = True
            else:
                self._other_horizons[horizon] = fitted
        return results

    def predict_with_anomaly_detection(
        self,
        raw: Optional[pd.DataFrame] = None,
        horizon_hours: Optional[float] = None,
    ) -> Dict[str, PredictionResult]:
        """Make h-step predictions with integrated anomaly detection.

        The newest row is the forecast origin. Features come from
        app.ml.features.build_features for the horizon in hours (default:
        self.horizon_hours, which is 1 hour unless set). A horizon other than
        the saved one is fitted on demand from the same rows and cached in
        memory. Returns only resource -> PredictionResult. Failures raise.
        """
        self.ensure_initialized()
        horizon = self.horizon_hours if horizon_hours is None else float(horizon_hours)
        self._check_and_retrain_if_needed()

        if raw is None:
            raw = self.load_large_training_dataset()
        if raw is None or len(raw) == 0:
            raise ValueError("No rows available for prediction")
        raw = raw.sort_values('timestamp').reset_index(drop=True)

        if horizon == self.horizon_hours and self.training_stats:
            active = {
                "models": self.models,
                "scalers": self.scalers,
                "feature_columns": self.feature_columns,
                "training_stats": self.training_stats,
            }
        elif horizon in self._other_horizons:
            active = self._other_horizons[horizon]
        else:
            _, fitted = self._fit_horizon(raw, horizon)
            if not fitted["training_stats"]:
                raise ValueError(f"Could not fit models for a {horizon:g}-hour horizon")
            self._other_horizons[horizon] = fitted
            active = fitted

        features, interval, _ = build_features(raw, horizon)
        df, _ = sorted_frame(raw, interval)
        feature_frame = features.dropna()
        if feature_frame.empty:
            raise ValueError(f"Not enough history for a {horizon:g}-hour horizon")
        feature_row = feature_frame.iloc[-1]
        latest = df.iloc[-1]

        predictions: Dict[str, PredictionResult] = {}
        for resource in self.target_columns:
            model = active["models"].get(resource)
            scaler = active["scalers"].get(resource)
            stats = active["training_stats"].get(resource)
            columns = active["feature_columns"].get(resource)
            if model is None or scaler is None or not stats or not columns:
                continue
            vector = np.array([[float(feature_row[name]) for name in columns]])
            predicted_usage = float(model.predict(scaler.transform(vector))[0])

            test_r2 = float(stats.get('test_r2', 0.0))
            confidence = max(0.0, min(1.0, test_r2))

            current_value = float(latest[resource])
            trend = 'increasing' if predicted_usage > current_value else 'decreasing'

            current_metrics = {
                'cpu_usage': float(latest['cpu_usage']),
                'memory_usage': float(latest['memory_usage']),
                'disk_usage': float(latest['disk_usage']),
                'queries_per_second': float(latest['queries_per_second']),
            }
            anomaly_results = anomaly_detector.detect_anomalies(current_metrics)
            anomaly_detected = bool(anomaly_results.get('has_anomalies', False))
            anomaly_info = None
            if anomaly_detected:
                for anomaly in anomaly_results.get('anomalies', []):
                    if anomaly.get('metric') == resource:
                        anomaly_info = anomaly
                        break

            feature_importance: Dict[str, float] = {}
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
                feature_importance = {k: float(v) for k, v in zip(columns, importance)}

            predictions[resource] = PredictionResult(
                predicted_usage=predicted_usage,
                confidence=confidence,
                trend=trend,
                anomaly_detected=anomaly_detected,
                anomaly_info=anomaly_info,
                feature_importance=feature_importance,
                prediction_horizon=int(round(horizon)),
                model_version=str(stats.get('model_type', 'unknown')),
                training_samples=int(stats.get('samples_used', 0))
            )

        if not predictions:
            raise ValueError("No trained models available for prediction")
        return predictions

    def _get_latest_model_version(self) -> int:
        """Get the latest model version from existing model files"""
        max_version = 0
        for resource in self.target_columns:
            if not self.models_dir.exists():
                break
            for file_path in self.models_dir.glob(f"{resource}_model_v*.pkl"):
                try:
                    version = int(file_path.stem.split('_v')[-1])
                    max_version = max(max_version, version)
                except (ValueError, IndexError):
                    continue
        return max_version

    def _increment_model_version(self) -> int:
        """Increment model version and return new version"""
        self.current_model_version += 1
        logger.info(f"Model version incremented to v{self.current_model_version}")
        return self.current_model_version

    def _get_versioned_filename(self, resource: str, file_type: str) -> str:
        """Get versioned filename for model files"""
        if file_type == "model":
            return f"{resource}_model_v{self.current_model_version}.pkl"
        if file_type == "scaler":
            return f"{resource}_scaler_v{self.current_model_version}.pkl"
        if file_type == "stats":
            return f"{resource}_stats_v{self.current_model_version}.json"
        return f"{resource}_{file_type}_v{self.current_model_version}"

    def _get_last_training_time(self) -> datetime:
        """Get the last training time from model stats"""
        latest_time = datetime.now() - timedelta(days=30)
        for resource, stats in (self.training_stats or {}).items():
            trained_at = stats.get('trained_at') if isinstance(stats, dict) else None
            if not trained_at:
                continue
            try:
                training_time = datetime.fromisoformat(str(trained_at).replace('Z', '+00:00'))
                if training_time.tzinfo is not None:
                    training_time = training_time.replace(tzinfo=None)
                if training_time > latest_time:
                    latest_time = training_time
            except Exception as e:
                logger.warning(f"Could not parse training time for {resource}: {e}")
        return latest_time

    def _check_and_retrain_if_needed(self) -> bool:
        """Retrain when the loaded models are older than 24 hours."""
        if self.last_trained is None:
            self.last_trained = datetime.now()
            return False
        if datetime.now() - self.last_trained > timedelta(hours=24):
            logger.info("ML models older than 24 hours, triggering retraining")
            try:
                df = self.load_large_training_dataset()
                if not df.empty:
                    self.train_enhanced_models(df)
                    self.save_all_models()
                    self.last_trained = datetime.now()
                    logger.info("ML models successfully retrained")
                    return True
                logger.warning("Insufficient data for retraining")
                return False
            except Exception as e:
                logger.error(f"ML retraining failed: {e}")
                return False
        return False

    def _load_existing_models(self):
        """Load existing trained models with versioning"""
        loaded_count = 0
        for resource in self.target_columns:
            model_path = self.models_dir / self._get_versioned_filename(resource, "model")
            scaler_path = self.models_dir / self._get_versioned_filename(resource, "scaler")
            stats_path = self.models_dir / self._get_versioned_filename(resource, "stats")

            if not model_path.exists():
                model_path = self.models_dir / f"{resource}_model.pkl"
                scaler_path = self.models_dir / f"{resource}_scaler.pkl"
                stats_path = self.models_dir / f"{resource}_stats.json"

            if model_path.exists() and scaler_path.exists() and stats_path.exists():
                try:
                    with open(stats_path, 'r') as f:
                        stats = json.load(f)
                    saved_horizon = stats.get('horizon_hours')
                    if saved_horizon is None or float(saved_horizon) != self.horizon_hours:
                        logger.info(
                            f"Skipping saved {resource} model: horizon {saved_horizon} "
                            f"does not match {self.horizon_hours:g}h"
                        )
                        continue
                    self.models[resource] = joblib.load(model_path)
                    self.scalers[resource] = joblib.load(scaler_path)
                    self.training_stats[resource] = stats
                    self.feature_columns[resource] = stats.get('features_used', [])
                    loaded_count += 1
                    logger.info(f"Loaded existing model for {resource} (version v{self.current_model_version})")
                except Exception as e:
                    logger.error(f"Failed to load {resource} model: {e}")

        logger.info(f"Loaded {loaded_count}/{len(self.target_columns)} existing models")

    def _ensure_models_trained(self):
        """Train models that have no training stats yet."""
        untrained_resources = [r for r in self.target_columns if r not in self.training_stats]
        if not untrained_resources:
            return
        logger.info(f"Training models for: {untrained_resources}")
        try:
            df = self.load_large_training_dataset()
            if not df.empty:
                self.train_enhanced_models(df)
                self.save_all_models()
                self.last_trained = datetime.now()
            else:
                logger.warning("Could not load training data, models remain untrained")
        except Exception as e:
            logger.error(f"Failed to train models: {e}")

    def save_all_models(self):
        """Save all trained models with versioning"""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        new_version = self._increment_model_version()
        for resource in self.target_columns:
            if resource in self.training_stats:
                try:
                    model_path = self.models_dir / self._get_versioned_filename(resource, "model")
                    joblib.dump(self.models[resource], model_path)
                    scaler_path = self.models_dir / self._get_versioned_filename(resource, "scaler")
                    joblib.dump(self.scalers[resource], scaler_path)
                    stats_path = self.models_dir / self._get_versioned_filename(resource, "stats")
                    with open(stats_path, 'w') as f:
                        stats_data = dict(self.training_stats[resource])
                        stats_data['model_version'] = new_version
                        json.dump(stats_data, f, indent=2, default=str)
                    logger.info(f"Saved {resource} model (version v{new_version})")
                except Exception as e:
                    logger.error(f"Failed to save {resource} model: {e}")

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about trained models (initializes on first call)."""
        self.ensure_initialized()
        info = {}
        for resource in self.target_columns:
            if resource in self.training_stats:
                stats = self.training_stats[resource]
                info[resource] = {
                    'model_type': stats.get('model_type', 'unknown'),
                    'training_samples': stats.get('samples_used', 0),
                    'test_r2': stats.get('test_r2', 0),
                    'test_mae': stats.get('test_mae', 0),
                    'features_count': len(stats.get('features_used', [])),
                    'trained_at': stats.get('trained_at', 'unknown'),
                    'feature_importance': stats.get('feature_importance', {})
                }
            else:
                info[resource] = {
                    'status': 'not_trained',
                    'message': 'Model not trained or insufficient data'
                }
        return info


# Global predictor instance. Construction is side-effect free.
enhanced_predictor = EnhancedResourcePredictor()
