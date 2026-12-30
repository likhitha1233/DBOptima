#!/usr/bin/env python3
"""Train the served predictor and run the rolling-origin h-step evaluation.

Usage (from the repository root):
    python -m app.ml.train
    python -m app.ml.train --days 14 --models-dir models

Trains the project's EnhancedResourcePredictor (the served model) on the rows
stored in the configured database (SQLite by default) and saves the default
1-hour models. Training uses the leak-free features in app.ml.features and the
same model classes/settings as the evaluation. The evaluation runs the
project's model types for 1, 6 and 24 hours ahead with chronological
rolling-origin folds on the same feature module. Models and baselines are
scored on the same rows; baselines are persistence, seasonal naive, moving
average, drift and seasonal naive + drift. Results are the mean and standard
deviation over folds plus the per-fold values. Writes
reports/training_metrics.json.

Prepare data first with:  python scripts/seed_demo_data.py
"""

import argparse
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

from app.core.config import settings  # noqa: E402
from app.core.database import create_tables, initialize_database  # noqa: E402
from app.ml.enhanced_predictor import RANDOM_STATE, EnhancedResourcePredictor  # noqa: E402
from app.ml.forecast import BASELINES, METHOD_LABELS, evaluate_forecast, write_report  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app.ml.train")


def _display_path(path: Path) -> str:
    """Relative path when inside the repository, else the full path."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _cell(stat):
    if stat["mean"] is None or stat["std"] is None:
        return "-"
    return f"{stat['mean']:.3f} ± {stat['std']:.3f}"


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the DBOptima resource predictor.")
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

    # Fixed seed for reproducible training and evaluation.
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

    try:
        evaluation = evaluate_forecast(df, interval_minutes=None)
    except ValueError as exc:
        print(f"ERROR: forecast evaluation failed: {exc}")
        sys.exit(1)

    report = {
        "command": "python -m app.ml.train",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "database": db_info,
        "days_back": args.days,
        "rows_loaded": int(len(df)),
        "models_saved_to": _display_path(predictor.models_dir),
        "model_version": predictor.current_model_version,
        "served_model": {
            "class": "app.ml.enhanced_predictor.EnhancedResourcePredictor",
            "features": "app.ml.features.build_features",
            "horizon_hours": predictor.horizon_hours,
            "model_types": {
                target: predictor.model_configs[target]["type"]
                for target in predictor.target_columns
            },
        },
    }
    report.update(evaluation)

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_report(report, report_path)

    print("=" * 100)
    print("DBOptima predictor training and h-step forecast evaluation")
    print("(SYNTHETIC data if you seeded the demo database)")
    print("=" * 100)
    print(
        f"Database: {db_info}   Rows loaded: {len(df)}   Days back: {args.days}   "
        f"Sampling interval: {report['sampling_interval_minutes']:g} min"
    )
    print(
        f"Horizons: {report['horizons_hours']} hours -> steps {report['horizon_steps']}   "
        f"Folds: {report['n_folds']}   random_state={report['random_state']}"
    )
    print("Protocol: expanding training window, chronological folds; features use past rows only.")
    print("Metrics are mean ± std over folds. MASE = MAE / seasonal-naive MAE.")
    for hours in report["horizons_hours"]:
        print("-" * 100)
        print(f"Horizon {hours} hour(s)")
        header = f"{'target':<14} {'method':<32} {'MAE':>17} {'RMSE':>17} {'R2':>17} {'MASE':>17}"
        print(header)
        for target in report["targets"]:
            entry = report["results"][target][str(hours)]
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
    print(f"Models saved to: {predictor.models_dir} (version v{predictor.current_model_version})")
    print(f"Report written to: {report_path}")


if __name__ == "__main__":
    main()
