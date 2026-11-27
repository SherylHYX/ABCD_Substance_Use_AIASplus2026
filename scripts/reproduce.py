"""Run validation, preprocessing, graph building, training, stacking and export."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

import yaml

from paper_spec import GRAPHS, PRIMARY_GRAPHS
from validate_input import validate_input

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(path, manifest):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary, path)


def run(args):
    cfg = copy.deepcopy(yaml.safe_load(args.config.read_text()))
    if args.smoke_test:
        data_path = ROOT / "tests/real_format.csv"
        cfg["training"].update(n_epochs=3, batch_size=64)
        cfg["abcd_data"].update(max_time=6, max_miss_frac=0.9)
        cfg.update(run_y_cols=["AlcoholSips_Ever", "Substance_Ever"], seeds=[0, 42])
    else:
        if not args.data_path:
            raise ValueError("Pass --data-path to the prepared study CSV (or set DATA_PATH), or use --smoke-test.")
        data_path = Path(args.data_path).expanduser().resolve()
    if not data_path.is_file():
        raise ValueError(f"CSV not found: {data_path}")
    if args.seed is not None:
        cfg["seeds"] = [args.seed]
    if args.n_epochs is not None:
        if args.n_epochs < 1:
            raise ValueError("--n-epochs must be positive")
        cfg["training"]["n_epochs"] = args.n_epochs
    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() and not args.smoke_test else "cpu"
    elif device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; choose --device cpu or install a compatible PyTorch build.")
    cfg["training"]["device"] = device
    out = (args.output_dir or ROOT / ("results/smoke_test" if args.smoke_test else "results/substance_onset")).resolve()
    graph_dir = out / "graphs"
    cfg.update(output_dir=str(out), graph_dir=str(graph_dir), tasks=[1, 2],
               run_gcn_graphs=PRIMARY_GRAPHS, run_tgcn_graphs=GRAPHS,
               run_tgcn_dynamic=True, run_tgcn_one_graph=True, run_task2_baselines=True)
    if out == ROOT / "reference_results" or ROOT / "reference_results" in out.parents:
        raise ValueError("Choose an output directory outside reference_results.")
    resolved_path = out / "resolved_config.yaml"
    commands = [
        ["preprocess.py", "--data-path", str(data_path), "--config", str(resolved_path)],
        ["experiments/build_graphs.py", "--data-path", str(data_path), "--config", str(resolved_path),
         "--output-dir", str(graph_dir), "--no-plots", "--graph-names", *GRAPHS],
        ["main.py", "--data-path", str(data_path), "--config", str(resolved_path)],
        ["experiments/stack_tgcn_xgboost.py", "--data-path", str(data_path), "--config", str(resolved_path),
         "--output-dir", str(out), "--graph-dir", str(graph_dir), "--device", device,
         "--y-cols", *cfg["run_y_cols"], "--seeds", *map(str, cfg["seeds"]), "--include-augmented-xgb", "--strict"],
        ["experiments/aggregate_substance_results.py", "--output-dir", str(out)],
        ["scripts/check_results.py", "--results-dir", str(out), "--seeds", *map(str, cfg["seeds"]), "--outcomes", *cfg["run_y_cols"]],
        ["scripts/export_paper_tables.py", "--results-dir", str(out), "--output-dir", str(out / "paper_tables"),
         "--seeds", *map(str, cfg["seeds"]), "--outcomes", *cfg["run_y_cols"]],
    ]
    if args.dry_run:
        print(yaml.safe_dump(cfg, sort_keys=False))
        for cmd in commands:
            print(shlex.join([sys.executable, *cmd]))
        return
    validate_input(data_path, cfg, paper_schema=not args.smoke_test)
    source_files = [ROOT / "main.py", ROOT / "preprocess.py"]
    for folder in ["analysis", "data", "experiments", "models", "utils", "scripts"]:
        source_files.extend(sorted((ROOT / folder).glob("*.py")))
    identity = {"data_sha256": sha256(data_path), "config": cfg,
                "python": platform.python_version(),
                "packages": {name: importlib.metadata.version(name) for name in [
                    "numpy", "pandas", "scipy", "scikit-learn", "torch", "xgboost", "shap", "networkx", "PyYAML", "python-docx"]},
                "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_files}}
    manifest_path = out / "run_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["identity"] != identity:
            raise ValueError("Run inputs, code, config or package versions changed. Use a new --output-dir to avoid stale results.")
    elif out.exists() and (list(out.glob("seed*")) or graph_dir.exists()):
        raise ValueError("Output contains results/graphs without a run manifest; use a fresh --output-dir.")
    out.mkdir(parents=True, exist_ok=True)
    resolved_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    manifest = {"identity": identity, "data_path": str(data_path),
                "started_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
                "commands": commands, "status": "running"}
    write_manifest(manifest_path, manifest)
    env = os.environ.copy()
    env["ABCD_CACHE_DIR"] = str(out / "cache")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    env["PYTHONUNBUFFERED"] = "1"
    try:
        for index, cmd in enumerate(commands, 1):
            if (index == 1 and args.skip_preprocess) or (index == 2 and args.skip_graphs):
                continue
            print(f"\n[{index}/{len(commands)}] {shlex.join(cmd)}", flush=True)
            subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, check=True)
    except BaseException:
        manifest["status"] = "failed"
        write_manifest(manifest_path, manifest)
        raise
    manifest.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat())
    write_manifest(manifest_path, manifest)
    print(f"\nCompleted and checked: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", default=os.environ.get("DATA_PATH"))
    parser.add_argument("--smoke-test", "--smoke-test-only", action="store_true", dest="smoke_test")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config.yaml")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--n-epochs", type=int)
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--skip-graphs", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved config and commands without writing files or training.")
    try:
        run(parser.parse_args())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"ERROR: {error}\n")
