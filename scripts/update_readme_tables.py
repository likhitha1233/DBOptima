#!/usr/bin/env python3
"""Fill README.md tables from reports/*.json and docs/API.md.

Usage (from the repository root):
    python scripts/update_readme_tables.py

Markers in README.md (keep them when you edit the README):
    <!-- BEGIN_ROUTES_TABLE --> ... <!-- END_ROUTES_TABLE -->      from docs/API.md
    <!-- BEGIN_TRAINING_TABLE --> ... <!-- END_TRAINING_TABLE -->  from reports/training_metrics.json
    <!-- BEGIN_EVALUATION_TABLE --> ... <!-- END_EVALUATION_TABLE --> from reports/model_evaluation.json
    <!-- BEGIN_ANOMALY_TABLE --> ... <!-- END_ANOMALY_TABLE -->    from reports/model_evaluation.json
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
REPORTS = ROOT / "reports"
DOCS_API = ROOT / "docs" / "API.md"


def replace_block(text, name, content):
    pattern = re.compile(
        r"(<!-- BEGIN_" + name + r" -->)(.*?)(<!-- END_" + name + r" -->)",
        re.DOTALL,
    )
    if not pattern.search(text):
        raise SystemExit(f"README.md is missing the {name} markers")
    return pattern.sub(lambda m: m.group(1) + "\n" + content.strip() + "\n" + m.group(3), text, count=1)


def routes_table():
    lines = DOCS_API.read_text(encoding="utf-8").splitlines()
    in_routes = False
    table = []
    for line in lines:
        if line.strip() == "## Routes":
            in_routes = True
            continue
        if in_routes and line.startswith("## "):
            break
        if in_routes and line.startswith("|"):
            table.append(line)
    if len(table) < 3:
        raise SystemExit("No route table found in docs/API.md; run scripts/export_openapi.py first")
    return "\n".join(table)


def training_table():
    data = json.loads((REPORTS / "training_metrics.json").read_text(encoding="utf-8"))
    rows = [
        "| Target | Method | Train R2 | Test R2 | Test MAE | Test RMSE | Train rows | Test rows |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for target in sorted(data["target_metrics"]):
        m = data["target_metrics"][target]
        test_rows = int(m["test_samples"])
        rows.append(
            f"| `{target}` | model ({m['model_type']}) | {m['train_r2']:.3f} | {m['test_r2']:.3f} | "
            f"{m['test_mae']:.3f} | {m['test_rmse']:.3f} | {int(m['train_samples'])} | {test_rows} |"
        )
        for name, label in (
            ("persistence", "persistence (previous value)"),
            ("moving_average_6", "moving average (6)"),
        ):
            b = m["baselines"][name]
            rows.append(
                f"| `{target}` | {label} | - | {b['r2']:.3f} | {b['mae']:.3f} | {b['rmse']:.3f} | - | {test_rows} |"
            )
    return "\n".join(rows)


def evaluation_table():
    data = json.loads((REPORTS / "model_evaluation.json").read_text(encoding="utf-8"))
    rows = [
        "| Target | Method | MAE | RMSE | R2 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for target in data["predictor"]["targets"]:
        entry = data["predictor"]["results"][target]
        methods = [
            (f"enhanced_predictor ({entry['model_type']})", entry["model"]),
            ("persistence", entry["persistence_baseline"]),
            ("moving average (6)", entry["moving_average_baseline"]),
        ]
        for label, metric in methods:
            rows.append(
                f"| `{target}` | {label} | {metric['mae']:.3f} | {metric['rmse']:.3f} | {metric['r2']:.3f} |"
            )
    return "\n".join(rows)


def anomaly_table():
    data = json.loads((REPORTS / "model_evaluation.json").read_text(encoding="utf-8"))
    a = data["anomaly_detector"]
    c = a["confusion"]
    rows = [
        "| Metric | Injected | TP | FP | FN | TN | Precision | Recall | F1 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        f"| `{a['metric']}` | {a['injected_anomalies']} | {c['tp']} | {c['fp']} | {c['fn']} | {c['tn']} | "
        f"{a['precision']:.3f} | {a['recall']:.3f} | {a['f1']:.3f} |",
    ]
    return "\n".join(rows)


def main():
    if not README.exists():
        raise SystemExit("README.md not found")
    text = README.read_text(encoding="utf-8")
    text = replace_block(text, "ROUTES_TABLE", routes_table())
    text = replace_block(text, "TRAINING_TABLE", training_table())
    text = replace_block(text, "EVALUATION_TABLE", evaluation_table())
    text = replace_block(text, "ANOMALY_TABLE", anomaly_table())
    README.write_text(text, encoding="utf-8")
    print("README.md tables updated from docs/API.md and reports/*.json")


if __name__ == "__main__":
    sys.exit(main())
