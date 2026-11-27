"""Export paper Tables 1–5 from aggregate JSONs, without ML dependencies."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from paper_spec import (SEEDS, OUTCOMES, OUTCOME_LABELS, PRIMARY_GRAPHS,
                        TASK1, TASK2, STACKS)

ROOT = Path(__file__).resolve().parents[1]
DOMAIN_RULES = [
    ("ZDemograph", "Demographic (Z)"), ("ZIndividual", "Individual"),
    ("ZFamily", "Family"), ("ZPeer", "Peer"), ("ZSchool", "School"),
    ("Zschool", "School"), ("ZNeighbor", "Neighborhood"),
    ("ZCultural", "Cultural"), ("ZStr", "Structural"),
    ("ZState", "Structural"), ("Demograph", "Demographic (binary)"),
]


def load_result(root, task, outcome, seed, model):
    path = root / f"seed{seed}" / f"task{task}_{outcome}" / f"{model}.json"
    if not path.is_file():
        raise ValueError(f"Missing result: {path}")
    return json.loads(path.read_text())


def metric_stats(root, task, outcome, model, metric, seeds):
    values = [load_result(root, task, outcome, s, model).get(f"{model}/{metric}") for s in seeds]
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError(f"Missing/non-finite {metric}: task{task}/{outcome}/{model}")
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def importance(root, task, outcome, model, seeds):
    by_feature = {}
    for seed in seeds:
        for name, value in load_result(root, task, outcome, seed, model).get("feature_importance", {}).items():
            if not math.isfinite(value):
                raise ValueError(f"Non-finite importance: {model}/{name}")
            by_feature.setdefault(name, []).append(value)
    if not by_feature:
        raise ValueError(f"No feature importance: {model}/{outcome}")
    features = {k: statistics.mean(v) for k, v in by_feature.items()}
    groups = {}
    for name, value in features.items():
        domain = next((label for prefix, label in DOMAIN_RULES if name.startswith(prefix)), "Other")
        groups.setdefault(domain, []).append(value)
    domains = {k: statistics.mean(v) for k, v in groups.items()}
    return sorted(features.items(), key=lambda x: -x[1]), sorted(domains.items(), key=lambda x: -x[1])


def write_table(out, name, headers, rows):
    with (out / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    lines = ["| " + " | ".join(map(str, headers)) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")


def export(root, out, seeds=SEEDS, outcomes=OUTCOMES, verify=False):
    out.mkdir(parents=True, exist_ok=True)
    checks = {}
    for number, task, metric, models in [
        (1, 1, "auc_roc", TASK1), (2, 2, "auc_roc", TASK2),
        (3, 2, "auc_pr", ["LSTM", "GRU", "XGBoost-temporal"] + [f"TGCN_{g}" for g in PRIMARY_GRAPHS] + STACKS),
    ]:
        rows = []
        for model in models:
            row = [model]
            for outcome in outcomes:
                mean, sd = metric_stats(root, task, outcome, model, metric, seeds)
                row.append(f"{mean:.3f} ± {sd:.3f}")
                checks[f"table{number}/{model}/{outcome}"] = [round(mean, 3), round(sd, 3)]
            rows.append(row)
        write_table(out, f"table{number}", [f"Model ({metric})"] + [OUTCOME_LABELS[OUTCOMES.index(o)] for o in outcomes], rows)

    rows = []
    for graph in PRIMARY_GRAPHS:
        for setting, model in [("Baseline fixed", f"TGCN_one_graph_{graph}"), ("Wave-specific", f"TGCN_{graph}")]:
            row = [graph, setting]
            for metric in ["auc_roc", "auc_pr"]:
                for outcome in outcomes:
                    mean, _ = metric_stats(root, 2, outcome, model, metric, seeds)
                    row.append(f"{mean:.3f}")
                    checks[f"table4/{model}/{metric}/{outcome}"] = round(mean, 3)
            rows.append(row)
    write_table(out, "table4", ["Graph", "Setting"] + [f"{m}: {o}" for m in ["AUC-ROC", "AUC-PR"] for o in outcomes], rows)

    rows = []
    details = {}
    for task, model in [(1, "XGBoost"), (2, "XGBoost-temporal")]:
        for outcome in outcomes:
            features, domains = importance(root, task, outcome, model, seeds)
            fmt = lambda terms: "; ".join(f"{n} {v:.3f}" for n, v in terms[:3])
            rows.append([outcome, f"Task {task} {model}", fmt(domains), fmt(features)])
            details[f"task{task}/{outcome}/{model}"] = {"features": dict(features), "domains": dict(domains)}
            checks[f"table5/task{task}/{outcome}"] = {
                "domains": [[n, round(v, 3)] for n, v in domains[:3]],
                "features": [[n, round(v, 3)] for n, v in features[:3]],
            }
    write_table(out, "table5", ["Outcome", "Model", "Leading domains", "Leading features"], rows)
    (out / "feature_importance.json").write_text(json.dumps(details, indent=2) + "\n")
    (out / "table_values.json").write_text(json.dumps(checks, indent=2) + "\n")
    if verify:
        expected = json.loads((ROOT / "docs/paper_expected.json").read_text())["values"]
        differences = [k for k, value in expected.items() if checks.get(k) != value]
        if differences:
            raise ValueError("Paper table mismatch: " + ", ".join(differences))
        print(f"Verified {len(expected)} rounded table entries against the paper.")
    print(f"Exported Tables 1–5 to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "reference_results")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/paper_tables")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--outcomes", nargs="+", choices=OUTCOMES, default=OUTCOMES)
    parser.add_argument("--verify-paper", action="store_true", help="Require the rounded paper values; intended for reference results.")
    args = parser.parse_args()
    try:
        export(args.results_dir, args.output_dir, args.seeds, args.outcomes, args.verify_paper)
    except (ValueError, OSError) as error:
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
