"""
Aggregate substance-onset per-model JSON files into summary.txt and DOCX.

Use this after parallel jobs finish, or whenever individual jobs overwrote the
top-level summary with a partial task/variant view.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import warnings
from typing import Any, Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from experiments.substance_onset import _aggregate_feature_importance, _write_summary


def _load_per_model_results(out_dir: str) -> Dict[Tuple[int, str, int], Dict[str, Any]]:
    all_results: Dict[Tuple[int, str, int], Dict[str, Any]] = {}
    pattern = os.path.join(out_dir, "seed*", "task*_*", "*.json")
    for json_path in sorted(glob.glob(pattern)):
        parts = os.path.normpath(json_path).split(os.sep)
        if len(parts) < 3:
            continue
        seed_dir = parts[-3]
        task_y_dir = parts[-2]
        model_file = parts[-1]
        if not model_file.endswith(".json"):
            continue
        try:
            seed = int(seed_dir.replace("seed", ""))
            task_id = int(task_y_dir.split("_")[0].replace("task", ""))
            y_name = "_".join(task_y_dir.split("_")[1:])
            model_key = model_file[:-5]
        except Exception:
            continue

        with open(json_path) as f:
            all_results.setdefault((task_id, y_name, seed), {})[model_key] = json.load(f)
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate existing substance-onset per-model JSON results."
    )
    parser.add_argument("--output-dir", default="results/substance_onset")
    args = parser.parse_args()

    out_dir = args.output_dir
    all_results = _load_per_model_results(out_dir)
    if not all_results:
        raise SystemExit(f"No per-model JSON files found under {out_dir}/seed*/task*_*/")

    seeds = sorted({seed for (_, _, seed) in all_results})
    tasks = sorted({task_id for (task_id, _, _) in all_results})
    y_vars = sorted({y_name for (_, y_name, _) in all_results})

    print(f"Found results: seeds={seeds}  tasks={tasks}  outcomes={y_vars}")
    _write_summary(all_results, seeds, y_vars, tasks, out_dir)

    try:
        _aggregate_feature_importance(all_results, seeds, y_vars, tasks, out_dir)
    except Exception as e:
        warnings.warn(f"Feature importance aggregation failed: {e}")

    try:
        from utils.result_docx import generate_summary_docx

        docx_path = os.path.join(out_dir, "summary_results.docx")
        generate_summary_docx(all_results, seeds, y_vars, tasks, out_dir, docx_path)
        print(f"Word summary -> {docx_path}")
    except Exception as e:
        warnings.warn(f"Word summary failed: {e}")


if __name__ == "__main__":
    main()
