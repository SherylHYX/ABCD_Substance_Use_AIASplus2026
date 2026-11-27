"""
Lower-level entry point for the ABCD AIAS+ 2026 prediction pipeline.
Use scripts/reproduce.py for the complete workflow and manifest safeguards.

Usage
-----
# Smoke test — no real data needed, uses tests/real_format.csv (~2 min)
    python main.py --smoke-test

# Step 1 — build peer-influence graphs (run once)
    python experiments/build_graphs.py --data-path /path/to/abcd_data.csv \\
                                        --output-dir results/substance_onset/graphs

# Step 2 — run full experiment (2 tasks × 4 outcomes × 5 seeds)
    python main.py --data-path /path/to/abcd_data.csv

# Override column names
    python main.py --data-path data.csv \\
                   --id-col participant_id \\
                   --time-col session_id \\
                   --y-cols AlcoholSips_Ever Alcohol_Ever Marijuana_Ever

# Override training settings
    python main.py --data-path data.csv --n-epochs 100 --device cuda
"""

from __future__ import annotations

import argparse
import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(__file__))

from experiments.substance_onset import run_substance_onset


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    if args.n_epochs is not None:
        cfg["training"]["n_epochs"] = args.n_epochs
    if args.device is not None:
        cfg["training"]["device"] = args.device
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.graph_dir is not None:
        cfg["graph_dir"] = args.graph_dir
    if args.z_only:
        cfg["z_only"] = True
    if args.skip_final_summary:
        cfg["skip_final_summary"] = True
    if args.skip_seed_aggregate:
        cfg["skip_seed_aggregate"] = True
    if args.tgcn_only:
        cfg["run_task2_baselines"] = False
    if args.gcn_graphs:
        cfg["run_gcn_graphs"] = list(args.gcn_graphs)
    if args.tgcn_graphs:
        cfg["run_tgcn_graphs"] = list(args.tgcn_graphs)
    if args.no_tgcn_one_graph:
        cfg["run_tgcn_one_graph"] = False
    if args.tgcn_one_graph_only:
        cfg["run_tgcn_dynamic"] = False
        cfg["run_tgcn_one_graph"] = True
    if args.seed is not None:
        cfg.setdefault("abcd_data", {})["seed"] = args.seed
        # When a single seed is specified, run only that seed
        # (used by run_parallel.sh to launch each seed as a separate process)
        cfg["seeds"] = [args.seed]

    if "abcd_data" not in cfg:
        cfg["abcd_data"] = {}
    if args.id_col is not None:
        cfg["abcd_data"]["id_col"] = args.id_col
    if args.time_col is not None:
        cfg["abcd_data"]["time_col"] = args.time_col
    # --y-cols overrides the evaluation targets.  If Substance_Ever is requested,
    # load the three primary raw columns so the derived target can be created,
    # but do not accidentally evaluate those primaries in this process.
    if args.y_cols:
        eval_req = list(args.y_cols)
        load_req = list(args.y_cols)
        _PRIMARIES = ["AlcoholSips_Ever", "Alcohol_Ever", "Marijuana_Ever"]
        if "Substance_Ever" in load_req:
            for p in _PRIMARIES:
                if p not in load_req:
                    load_req = [p] + load_req
        cfg["abcd_data"]["y_cols"] = [c for c in load_req if c != "Substance_Ever"]
        cfg["run_y_cols"]          = eval_req
    if args.task_id is not None:
        cfg["tasks"] = [args.task_id]
    return cfg


def smoke_test_config(cfg: dict) -> dict:
    """
    Minimal config for the substance-onset smoke test.
    Uses tests/real_format.csv so no real data is required.
    Runs 2 tasks × 2 outcomes × 2 seeds — completes in ~2 min.
    """
    cfg["training"]["n_epochs"]  = 3
    cfg["training"]["batch_size"] = 64
    cfg["run_y_cols"] = ["AlcoholSips_Ever", "Substance_Ever"]
    cfg["tasks"]      = [1, 2]
    cfg["seeds"]      = [0, 42]
    cfg["graph_dir"]  = "graphs/demo"
    cfg["output_dir"] = "results/smoke_test"
    cfg["abcd_data"]["max_miss_frac"] = 0.9
    cfg["abcd_data"]["max_time"]      = 6
    return cfg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="ABCD AIAS+ 2026 Substance-Use Prediction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Data
    parser.add_argument("--data-path",  type=str,
                        default=os.environ.get("DATA_PATH"),
                        help="Path to the prepared ABCD CSV (or set DATA_PATH)")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Quick end-to-end test using tests/real_format.csv (~2 min)")
    parser.add_argument("--config",     type=str, default="configs/config.yaml")

    # Column-name overrides
    parser.add_argument("--id-col",   type=str, default=None,
                        help="Individual ID column  (default: participant_id)")
    parser.add_argument("--time-col", type=str, default=None,
                        help="Wave/session column   (default: session_id)")
    parser.add_argument("--y-cols",   type=str, nargs="+", default=None,
                        help="Outcome column(s)     (default: AlcoholSips_Ever "
                             "Alcohol_Ever Marijuana_Ever).  Substance_Ever is "
                             "always added automatically.")

    # Training overrides
    parser.add_argument("--task-id",    type=int,  default=None, choices=[1, 2],
                        help="Run only this task (1=cross-sectional, 2=longitudinal). "
                             "Omit to run both.")
    parser.add_argument("--n-epochs", type=int,  default=None)
    parser.add_argument("--device",   type=str,  default=None,
                        choices=["cpu", "cuda", "mps"])
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--graph-dir",  type=str, default=None,
                        help="Directory containing/prebuilding graph .npz files")
    parser.add_argument("--z-only", action="store_true",
                        help="Run Z-only method variants and ignore demographic features")
    parser.add_argument("--skip-final-summary", action="store_true",
                        help="Skip summary/docx aggregation in this process")
    parser.add_argument("--skip-seed-aggregate", action="store_true",
                        help="Do not write seed-level task{T}_{Y}.json aggregate files")
    parser.add_argument("--tgcn-only", action="store_true",
                        help="For Task 2, skip LSTM/GRU/XGBoost-temporal and run only T-GCN variants")
    parser.add_argument("--gcn-graphs", type=str, nargs="+", default=None,
                        help="Restrict Task 1 GCN variants to these graph names")
    parser.add_argument("--tgcn-graphs", type=str, nargs="+", default=None,
                        help="Restrict Task 2 T-GCN variants to these graph names")
    parser.add_argument("--no-tgcn-one-graph", action="store_true",
                        help="Do not run TGCN_one_graph_* variants")
    parser.add_argument("--tgcn-one-graph-only", action="store_true",
                        help="Run only TGCN_one_graph_* variants")
    parser.add_argument("--seed",     type=int,  default=None)

    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args)

    if args.smoke_test:
        # --smoke-test ALWAYS uses the committed synthetic CSV (N=200),
        # never the real ABCD data — even if --data-path was supplied or
        # the server default path points to the real dataset.
        data_path = "tests/real_format.csv"
        if not os.path.exists(data_path):
            parser.error(f"Smoke-test CSV not found: {data_path}\n"
                         "Run from the repo root or check tests/real_format.csv exists.")
        cfg = smoke_test_config(cfg)
        cfg["training"]["device"] = args.device or "cpu"
        # Re-apply CLI overrides that must take precedence over smoke_test_config.
        if args.output_dir is not None:
            cfg["output_dir"] = args.output_dir
        if args.graph_dir is not None:
            cfg["graph_dir"] = args.graph_dir
        if args.z_only:
            cfg["z_only"] = True
        # Re-apply --task-id so run_parallel.sh can exercise Task 1 and Task 2
        # in separate invocations (mirroring the real parallel run).
        if args.task_id is not None:
            cfg["tasks"] = [args.task_id]
        if args.seed is not None:
            cfg["seeds"] = [args.seed]
        task_label = f"Task {args.task_id}" if args.task_id else "Task 1 + Task 2"
        print(f"Running substance-onset smoke test  ({data_path})")
        print(f"  Tasks   : {task_label}")
        print("  Outcomes: AlcoholSips_Ever, Substance_Ever")
        print(f"  Seeds   : {cfg['seeds']}")
        if cfg.get("z_only", False):
            print("  Variant : Z-only")
    else:
        if args.data_path is None:
            parser.error("--data-path is required (or use --smoke-test)")
        data_path = args.data_path

    if cfg.get("output_dir") in (None, "results/aim1"):
        cfg["output_dir"] = "results/substance_onset"
    os.makedirs(cfg["output_dir"], exist_ok=True)

    run_substance_onset(cfg, data_path=data_path)


if __name__ == "__main__":
    main()
