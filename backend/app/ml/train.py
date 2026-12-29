#!/usr/bin/env python3
"""Train the enhanced resource predictor from database_metrics.

Usage (from the repository root):
    python -m app.ml.train
    python -m app.ml.train --days 14 --models-dir models

Trains the project's EnhancedResourcePredictor on the rows stored in the
configured database (SQLite by default), uses a chronological holdout (last
20% of rows, no shuffling) and a fixed random state, prints the holdout
metrics and writes reports/training_metrics.json.

Prepare data first with:  python scripts/seed_demo_data.py
"""

import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import numpy as np  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.database import create_tables, initialize_database  # noqa: E402
from app.ml.enhanced_predictor import RANDOM_STATE, EnhancedResourcePredictor  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app.ml.train")


def _display_path(path: Path) -> str:
    """Relative path when inside the repository, else the full path."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def baseline_metrics(df, target, test_samples):
    """Score two baselines on the model's test rows (the last 20% of rows).

    The baselines are read from the lag-1 and rolling-mean-6 feature columns:
    the previous actual value and the mean of the previous 6 actual values.
    Both use only earlier rows, and the rows are the same test rows the model
    is scored on.
    """
    y_test = df[target].iloc[-test_samples:]
    out = {}
    for name, column, description in (
        ("persistence", f"{target}_lag_1", "previous actual value"),
        ("moving_average_6", f"{target}_rolling_mean_6", "mean of the previous 6 actual values"),
    ):
        predicted = df[column].iloc[-test_samples:]
        out[name] = {
            "description": description,
            "mae": float(mean_absolute_error(y_test, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
            "r2": float(r2_score(y_test, predicted)),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="Train the DBOptima resource predictor.")
    parser.add_argument("--days", type=int, default=30, help="Use rows from the last N days (default 30).")
    parser.add_argument(
        "--models-dir",
        default=os.environ.get("MODELS_DIR", str(ROOT / "models")),
        help="Folder for trained models (default: MODELS_DIR or models/).",
    )
    parser.add_argument(
        "--report",
        default=str(ROOT / "reports" / "training_metrics.json"),
        help="Where to write the JSON report.",
    )
    args = parser.parse_args()

    # Fixed seed for reproducible training.
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    db_info = f"{settings.db_type}"
    if settings.db_type == "sqlite":
        db_info = f"sqlite ({settings.db_name})"

    initialize_database()
    create_tables()

    predictor = EnhancedResourcePredictor(models_dir=args.models_dir)
    df = predictor.load_large_training_dataset(days_back=args.days)
    if df.empty:
        print("ERROR: no training data loaded from database_metrics.")
        print("Seed SYNTHETIC demo data first:  python scripts/seed_demo_data.py")
        sys.exit(1)

    results = predictor.train_enhanced_models(df)
    failed = {name: res["error"] for name, res in results.items() if "error" in res}
    if failed or not results:
        print(f"ERROR: training failed for: {failed or 'all targets'}")
        sys.exit(1)

    predictor.current_model_version = predictor._get_latest_model_version()
    predictor.save_all_models()

    targets = {}
    for name, stats in predictor.training_stats.items():
        targets[name] = {
            "model_type": stats.get("model_type"),
            "train_samples": stats.get("samples_used"),
            "test_samples": stats.get("test_samples"),
            "features_count": len(stats.get("features_used", [])),
            "train_r2": stats.get("train_r2"),
            "test_r2": stats.get("test_r2"),
            "train_mae": stats.get("train_mae"),
            "test_mae": stats.get("test_mae"),
            "train_rmse": stats.get("train_rmse"),
            "test_rmse": stats.get("test_rmse"),
            "baselines": baseline_metrics(df, name, int(stats["test_samples"])),
        }

    report = {
        "command": "python -m app.ml.train",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "database": db_info,
        "days_back": args.days,
        "rows_loaded": int(len(df)),
        "targets": sorted(targets.keys()),
        "split": "chronological holdout: first 80% of rows train, last 20% test, no shuffling",
        "random_state": RANDOM_STATE,
        "target_metrics": targets,
        "models_saved_to": _display_path(predictor.models_dir),
        "model_version": predictor.current_model_version,
    }

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("=" * 86)
    print("DBOptima predictor training (SYNTHETIC data if you seeded the demo database)")
    print("=" * 86)
    print(f"Database: {db_info}   Rows loaded: {len(df)}   Days back: {args.days}")
    print(f"Split: {report['split']}   random_state={RANDOM_STATE}")
    header = f"{'target':<14} {'model':<18} {'train_R2':>9} {'test_R2':>9} {'test_MAE':>9} {'test_RMSE':>10} {'train_n':>8} {'test_n':>7}"
    print(header)
    print("-" * len(header))
    for name in report["targets"]:
        m = targets[name]
        print(
            f"{name:<14} {str(m['model_type']):<18} {m['train_r2']:>9.3f} {m['test_r2']:>9.3f} "
            f"{m['test_mae']:>9.3f} {m['test_rmse']:>10.3f} {int(m['train_samples']):>8} {int(m['test_samples']):>7}"
        )
    print(f"Models saved to: {predictor.models_dir} (version v{predictor.current_model_version})")
    print(f"Report written to: {report_path}")


if __name__ == "__main__":
    main()
