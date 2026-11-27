"""Require every requested paper model, seed and outcome to have finite metrics."""
import argparse
import json
import math
from pathlib import Path

from paper_spec import SEEDS, OUTCOMES, METRICS, expected_models


def check_results(root, seeds=SEEDS, outcomes=OUTCOMES):
    count = 0
    errors = []
    for seed in seeds:
        for task in [1, 2]:
            for outcome in outcomes:
                for model in expected_models(task):
                    path = Path(root) / f"seed{seed}" / f"task{task}_{outcome}" / f"{model}.json"
                    try:
                        result = json.loads(path.read_text())
                        for metric in METRICS:
                            value = result.get(f"{model}/{metric}")
                            if not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
                                raise ValueError(f"invalid {metric}")
                        if model in ["XGBoost", "XGBoost-temporal"] and not result.get("feature_importance"):
                            raise ValueError("missing SHAP feature importance")
                        count += 1
                    except (OSError, ValueError, TypeError) as error:
                        errors.append(f"{path}: {error}")
    if errors:
        raise ValueError("\n".join(errors))
    print(f"Validated {count} model results: all requested tasks, seeds, outcomes and metrics present.")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("reference_results"))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--outcomes", nargs="+", choices=OUTCOMES, default=OUTCOMES)
    args = parser.parse_args()
    try:
        check_results(args.results_dir, args.seeds, args.outcomes)
    except ValueError as error:
        parser.exit(1, f"ERROR: {error}\n")
