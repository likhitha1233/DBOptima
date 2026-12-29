#!/usr/bin/env python3
"""
Enhanced ML Predictor with Large Dataset Support and Anomaly Integration

Importing this module has no side effects. Models are loaded or trained only
when ensure_initialized() is called (server startup or first use).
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

logger = logging.getLogger(__name__)

RANDOM_STATE = 42

# Features that contain the target value of the same row. They must never be
# used as inputs for that target, or the model would copy the target.
LEAKY_FEATURES = {
    'cpu_usage': {'cpu_usage', 'cpu_memory_ratio', 'business_cpu_load'},
    'memory_usage': {'memory_usage', 'cpu_memory_ratio'},
    'disk_usage': {'disk_usage'},
}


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

    def __init__(self, models_dir: Optional[str] = None):
        self.models_dir = Path(models_dir or os.environ.get("MODELS_DIR", "models"))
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

                raw = pd.DataFrame(data)
                return self.build_features(raw)
        except Exception as e:
            logger.error(f"Failed to load training dataset: {e}")
            return pd.DataFrame()

    def build_features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Build time and lag features from raw database_metrics rows.

        Lag and rolling features are computed only from earlier rows, so the
        current value of a target is never an input for that target.
        """
        df = raw.copy()
        df['timestamp'] = df['timestamp'].map(_to_datetime)
        df = df.sort_values('timestamp').reset_index(drop=True)
        for target in self.target_columns:
            past = df[target].shift(1)
            df[f'{target}_lag_1'] = past.fillna(df[target].iloc[0])
            df[f'{target}_lag_2'] = df[target].shift(2).fillna(df[target].iloc[0])
            df[f'{target}_lag_24'] = df[target].shift(24).fillna(df[target].iloc[0])
            for window in [6, 12, 24]:
                df[f'{target}_rolling_mean_{window}'] = past.rolling(window=window, min_periods=1).mean().fillna(df[target].iloc[0])
                df[f'{target}_rolling_std_{window}'] = past.rolling(window=window, min_periods=1).std().fillna(0)
        df['cpu_memory_ratio'] = df['cpu_usage'] / (df['memory_usage'] + 1)
        df['load_per_connection'] = df['queries_per_second'] / (df['connections'] + 1)
        df['slow_query_ratio'] = df['slow_queries'] / (df['queries_per_second'] + 1)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['business_cpu_load'] = df['is_business_hours'] * df['cpu_usage']
        df['weekend_factor'] = df['is_weekend'] * df['queries_per_second']
        return df.dropna()

    def train_enhanced_models(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Train all target models on a time-ordered dataset."""
        if len(df) < self.min_training_samples:
            raise ValueError(f"Insufficient data: {len(df)} samples (need {self.min_training_samples})")
        if 'timestamp' in df.columns:
            df = df.sort_values('timestamp').reset_index(drop=True)

        training_results = {}
        for resource in self.target_columns:
            if resource not in df.columns:
                logger.warning(f"Target {resource} not found in dataset")
                continue
            try:
                result = self._train_single_model(resource, df)
                training_results[resource] = result
                logger.info(f"Trained {resource} model: R2={result['test_r2']:.3f}")
            except Exception as e:
                logger.error(f"Failed to train {resource} model: {e}")
                training_results[resource] = {'error': str(e)}
        return training_results

    def feature_names_for(self, resource: str, df: pd.DataFrame) -> list:
        """Feature columns for one target. Drops targets, timestamp and leaks."""
        blocked = set(self.target_columns) | {'timestamp'} | LEAKY_FEATURES.get(resource, set())
        return [col for col in df.columns if col not in blocked]

    def _train_single_model(self, resource: str, df: pd.DataFrame) -> Dict[str, float]:
        """Train one model with a chronological holdout (last 20% of rows)."""
        if resource not in self.models:
            self.models[resource] = self._new_model(self.model_configs[resource])
        if resource not in self.scalers:
            self.scalers[resource] = StandardScaler()

        feature_columns = self.feature_names_for(resource, df)
        X = df[feature_columns].copy()
        y = df[resource].copy()

        valid_mask = ~(X.isnull().any(axis=1) | y.isnull())
        X = X[valid_mask]
        y = y[valid_mask]

        if len(X) < 50:
            raise ValueError(f"Insufficient valid samples for {resource}: {len(X)}")

        # Chronological split: first 80% train, last 20% test. No shuffling.
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        X_train_scaled = self.scalers[resource].fit_transform(X_train)
        X_test_scaled = self.scalers[resource].transform(X_test)

        self.models[resource].fit(X_train_scaled, y_train)
        y_train_pred = self.models[resource].predict(X_train_scaled)
        y_test_pred = self.models[resource].predict(X_test_scaled)

        train_r2 = r2_score(y_train, y_train_pred)
        test_r2 = r2_score(y_test, y_test_pred)
        train_mae = mean_absolute_error(y_train, y_train_pred)
        test_mae = mean_absolute_error(y_test, y_test_pred)
        train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))

        feature_importance = {}
        if hasattr(self.models[resource], 'feature_importances_'):
            importance = self.models[resource].feature_importances_
            feature_importance = {k: float(v) for k, v in zip(feature_columns, importance)}

        self.feature_columns[resource] = feature_columns
        self.model_ready = True
        self.training_stats[resource] = {
            'train_r2': float(train_r2),
            'test_r2': float(test_r2),
            'train_mae': float(train_mae),
            'test_mae': float(test_mae),
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'samples_used': int(len(X_train)),
            'test_samples': int(len(X_test)),
            'features_used': feature_columns,
            'trained_at': datetime.now().isoformat(),
            'model_type': self.model_configs[resource]['type'],
            'feature_importance': feature_importance
        }
        return {
            'train_r2': float(train_r2),
            'test_r2': float(test_r2),
            'train_mae': float(train_mae),
            'test_mae': float(test_mae),
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'feature_importance': feature_importance
        }

    def predict_with_anomaly_detection(self, features: Dict[str, Any] = None) -> Dict[str, PredictionResult]:
        """Make predictions with integrated anomaly detection.

        Returns only resource -> PredictionResult. Failures raise.
        """
        self.ensure_initialized()
        self._check_and_retrain_if_needed()

        if features is None:
            features = self._generate_current_features()

        predictions: Dict[str, PredictionResult] = {}

        for resource in self.target_columns:
            if resource not in self.models or not self.training_stats.get(resource):
                continue
            if resource not in self.scalers:
                continue
            X = self._prepare_prediction_features(resource, features)
            X_scaled = self.scalers[resource].transform(X)
            predicted_usage = float(self.models[resource].predict(X_scaled)[0])

            test_r2 = float(self.training_stats[resource].get('test_r2', 0.0))
            confidence = max(0.0, min(1.0, test_r2))

            current_value = float(features.get(resource, 0.0) or 0.0)
            trend = 'increasing' if predicted_usage > current_value else 'decreasing'

            current_metrics = {
                'cpu_usage': float(features.get('cpu_usage', features.get('cpu_percent', 0.0)) or 0.0),
                'memory_usage': float(features.get('memory_usage', features.get('memory_percent', 0.0)) or 0.0),
                'disk_usage': float(features.get('disk_usage', features.get('disk_percent', 0.0)) or 0.0),
                'queries_per_second': float(features.get('queries_per_second', 0.0) or 0.0)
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
            if hasattr(self.models[resource], 'feature_importances_'):
                importance = self.models[resource].feature_importances_
                feature_columns = self.feature_columns.get(resource, [])
                feature_importance = {k: float(v) for k, v in zip(feature_columns, importance)}

            predictions[resource] = PredictionResult(
                predicted_usage=predicted_usage,
                confidence=confidence,
                trend=trend,
                anomaly_detected=anomaly_detected,
                anomaly_info=anomaly_info,
                feature_importance=feature_importance,
                prediction_horizon=24,
                model_version=str(self.training_stats[resource].get('model_type', 'unknown')),
                training_samples=int(self.training_stats[resource].get('samples_used', 0))
            )

        if not predictions:
            raise ValueError("No trained models available for prediction")
        return predictions

    def _generate_current_features(self) -> Dict[str, Any]:
        """Build a feature dict from the latest database_metrics row."""
        try:
            if SessionLocal is None:
                raise ValueError("Database is not initialized")
            with SessionLocal() as db:
                query = text("""
                    SELECT cpu_usage, memory_usage, disk_usage, connections,
                           queries_per_second, slow_queries, timestamp
                    FROM database_metrics
                    ORDER BY timestamp DESC
                    LIMIT 1
                """)
                result = db.execute(query).fetchone()
                if not result:
                    raise ValueError("No current metrics found")

                latest_time = _to_datetime(result[6])
                features = {
                    'hour_of_day': latest_time.hour,
                    'day_of_week': latest_time.weekday(),
                    'day_of_month': latest_time.day,
                    'month': latest_time.month,
                    'quarter': (latest_time.month - 1) // 3 + 1,
                    'is_weekend': 1 if latest_time.weekday() >= 5 else 0,
                    'is_business_hours': 1 if 9 <= latest_time.hour <= 17 else 0,
                    'cpu_usage': float(result[0]) if result[0] is not None else 0.0,
                    'memory_usage': float(result[1]) if result[1] is not None else 0.0,
                    'disk_usage': float(result[2]) if result[2] is not None else 0.0,
                    'connections': int(result[3]) if result[3] is not None else 0,
                    'queries_per_second': float(result[4]) if result[4] is not None else 0.0,
                    'slow_queries': int(result[5]) if result[5] is not None else 0.0
                }
                for target in self.target_columns:
                    features[f'{target}_lag_1'] = features[target] * 0.95
                    features[f'{target}_lag_2'] = features[target] * 0.90
                    features[f'{target}_lag_24'] = features[target] * 0.85
                    for window in [6, 12, 24]:
                        features[f'{target}_rolling_mean_{window}'] = features[target] * 0.95
                        features[f'{target}_rolling_std_{window}'] = 0.0
                features['cpu_memory_ratio'] = features['cpu_usage'] / (features['memory_usage'] + 1)
                features['load_per_connection'] = features['queries_per_second'] / (features['connections'] + 1)
                features['slow_query_ratio'] = features['slow_queries'] / (features['queries_per_second'] + 1)
                features['hour_sin'] = np.sin(2 * np.pi * features['hour_of_day'] / 24)
                features['hour_cos'] = np.cos(2 * np.pi * features['hour_of_day'] / 24)
                features['day_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
                features['day_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
                features['business_cpu_load'] = features['is_business_hours'] * features['cpu_usage']
                features['weekend_factor'] = features['is_weekend'] * features['queries_per_second']
                return features
        except Exception as e:
            logger.error(f"Failed to generate current features: {e}")
            raise ValueError(f"Feature generation failed: {e}")

    def _prepare_prediction_features(self, resource: str, features: Dict[str, Any]) -> np.ndarray:
        """Align a feature dict to the feature columns of one trained model."""
        reference_features = self.feature_columns.get(resource)
        if not reference_features:
            raise ValueError(f"No trained model available for {resource}")
        feature_vector = [float(features.get(name, 0.0) or 0.0) for name in reference_features]
        return np.array([feature_vector])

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

            if model_path.exists() and scaler_path.exists():
                try:
                    self.models[resource] = joblib.load(model_path)
                    self.scalers[resource] = joblib.load(scaler_path)
                    if stats_path.exists():
                        with open(stats_path, 'r') as f:
                            self.training_stats[resource] = json.load(f)
                        if 'features_used' in self.training_stats[resource]:
                            self.feature_columns[resource] = self.training_stats[resource]['features_used']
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
