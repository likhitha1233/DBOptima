#!/usr/bin/env python3
"""Fill README.md tables from reports/*.json and docs/API.md.

Usage (from the repository root):
    python scripts/update_readme_tables.py

Markers in README.md (keep them when you edit the README):
    <!-- BEGIN_ROUTES_TABLE --> ... <!-- END_ROUTES_TABLE -->         from docs/API.md
    <!-- BEGIN_FORECAST_TABLES --> ... <!-- END_FORECAST_TABLES -->   from reports/training_metrics.json
    <!-- BEGIN_ANOMALY_TABLE --> ... <!-- END_ANOMALY_TABLE -->       from reports/model_evaluation.json
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ml.forecast import BASELINES, METHOD_LABELS  # noqa: E402

README = ROOT / "README.md"
REPORTS = ROOT / "reports"
DOCS_API = ROOT / "docs" / "API.md"

SYNTHETIC_SENTENCE = (
    "All series are SYNTHETIC (seeded generator with daily seasonality, trend and noise); "
    "the results show that the pipeline works, not how it performs on real databases."
)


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


def _fmt(stat):
    if stat.get("mean") is None or stat.get("std") is None:
        return "-"
    return f"{stat['mean']:.3f} ± {stat['std']:.3f}"


def forecast_tables():
    data = json.loads((REPORTS / "training_metrics.json").read_text(encoding="utf-8"))
    lines = [SYNTHETIC_SENTENCE, ""]
    for hours in data["horizons_hours"]:
        label = "hour" if int(hours) == 1 else "hours"
        lines.append(f"#### Horizon {hours} {label}")
        lines.append("")
        lines.append(
            "| Target | Method | MAE | RMSE | R2 | MASE | "
            "Wins vs best baseline (MAE) | Verdict |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for target in sorted(data["targets"]):
            entry = data["results"][target][str(hours)]
            comparison = entry["model_vs_best_baseline"]
            methods = [("model", f"model ({entry['model_type']})")]
            methods += [(method, METHOD_LABELS[method]) for method in BASELINES]
            for key, label_method in methods:
                summary = entry["summary"][key]
                if key == "model":
                    wins = (
                        f"{comparison['mae_wins']}/{comparison['folds']} folds "
                        f"vs {comparison['best_baseline']}"
                    )
                    verdict = comparison["verdict"]
                else:
                    wins = "-"
                    verdict = "-"
                lines.append(
                    f"| `{target}` | {label_method} | {_fmt(summary['mae'])} | "
                    f"{_fmt(summary['rmse'])} | {_fmt(summary['r2'])} | "
                    f"{_fmt(summary['mase'])} | {wins} | {verdict} |"
                )
        lines.append("")
    return "\n".join(lines).rstrip()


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
    text = replace_block(text, "FORECAST_TABLES", forecast_tables())
    text = replace_block(text, "ANOMALY_TABLE", anomaly_table())
    README.write_text(text, encoding="utf-8")
    print("README.md tables updated from docs/API.md and reports/*.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
