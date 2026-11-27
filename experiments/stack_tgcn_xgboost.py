"""
Stack Task-2 XGBoost-temporal with saved T-GCN graph risk scores.

This script reuses existing Task-2 T-GCN checkpoints, regenerates their
per-subject risk scores, and evaluates small interpretable ensembles:

  1. XGBoost_TGCN_score_logit_*:
     Logistic meta-model trained on the validation split using four scores:
     XGBoost-temporal, TGCN_fam, TGCN_knn_sym_k5, TGCN_cos_d005.

  2. XGBoost_TGCN_score_xgb_*:
     XGBoost meta-model trained on the same validation scores.

  3. Optional XGBoost_TGCN_augmented_*:
     XGBoost trained on raw flattened Task-2 features plus the three T-GCN
     scores. This is included as an exploratory mode because the T-GCN scores
     for train nodes are in-sample with respect to the saved T-GCN checkpoint.

The score-level models keep the graph contribution easy to inspect: each graph
enters as one risk-score feature rather than as an opaque embedding vector.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.abcd_loader import ABCDDataConfig, ABCDRealDataset
from experiments.substance_onset import (
    ALL_Y_VARS,
    SEEDS,
    _adj_to_torch_sparse,
    _checkpoint_path,
    _load_or_create_splits,
    _metrics,
    _run_xgboost,
    _save_model_result,
)
from models.lstm_model import TemporalGCNClassifier


DEFAULT_GRAPHS = ["fam", "knn_sym_k5", "cos_d005"]
PRIMARY_Y_VARS = ["AlcoholSips_Ever", "Alcohol_Ever", "Marijuana_Ever"]
METRIC_KEYS = ("auc_roc", "auc_pr", "bal_acc", "f1_macro")


def _server_data_default() -> Optional[str]:
    return os.environ.get("DATA_PATH")


def _load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def _resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        warnings.warn("CUDA was requested but is unavailable; falling back to CPU.")
        return "cpu"
    return requested


def _default_graph_dir(out_dir: str, cfg: Dict[str, Any], z_only: bool) -> str:
    preferred = os.path.join(out_dir, "Z_only_graphs" if z_only else "graphs")
    if os.path.isdir(preferred):
        return preferred
    return cfg.get("graph_dir", preferred)


def _requested_y_cols(args: argparse.Namespace, cfg: Dict[str, Any]) -> List[str]:
    if args.y_cols:
        return list(args.y_cols)
    if args.smoke_test:
        return ["AlcoholSips_Ever", "Substance_Ever"]
    return list(cfg.get("run_y_cols", ALL_Y_VARS))


def _set_dataset_y_cols(cfg: Dict[str, Any], y_cols: Sequence[str]) -> None:
    abcd = cfg.setdefault("abcd_data", {})
    load_cols = list(y_cols)
    if "Substance_Ever" in load_cols:
        for y_name in reversed(PRIMARY_Y_VARS):
            if y_name not in load_cols:
                load_cols.insert(0, y_name)
    abcd["y_cols"] = [y for y in load_cols if y != "Substance_Ever"]


def _load_dataset(
    data_path: str,
    cfg: Dict[str, Any],
    y_cols: Sequence[str],
) -> ABCDRealDataset:
    _set_dataset_y_cols(cfg, y_cols)
    data_kw = cfg.get("abcd_data", {})
    data_cfg = ABCDDataConfig(
        **{
            k: v
            for k, v in data_kw.items()
            if k in ABCDDataConfig.__dataclass_fields__
        }
    )
    data_cfg.graph_method = "none"
    return ABCDRealDataset(data_path, config=data_cfg)


def _prepare_task2_features(
    dataset: ABCDRealDataset,
    y_name: str,
    train_idx: np.ndarray,
    z_only: bool,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    X_tensor, y_tensor = dataset.get_task2_data(y_name)
    X_np = X_tensor.numpy()
    feature_names = list(dataset.feature_names)

    if z_only:
        z_idx = np.where(~dataset.demo_feature_mask)[0]
        X_np = X_np[:, :, z_idx]
        feature_names = [feature_names[i] for i in z_idx]

    _, _, n_feat = X_np.shape
    train_flat = X_np[train_idx].reshape(-1, n_feat)
    train_mean = np.nanmean(train_flat, axis=0)
    train_std = np.nanstd(train_flat, axis=0)
    train_std[train_std == 0] = 1.0
    train_mean = np.where(np.isfinite(train_mean), train_mean, 0.0)

    X_sc = (X_np - train_mean) / train_std
    if not np.isfinite(X_sc).all():
        X_sc = np.where(np.isfinite(X_sc), X_sc, 0.0)

    return X_sc.astype(np.float32), y_tensor.numpy().astype(int), feature_names


def _load_graph_adjs(
    graph_dir: str,
    graph_name: str,
    n_timesteps: int,
    one_graph: bool,
) -> sp.csr_matrix | List[sp.csr_matrix]:
    ts_dir = os.path.join(graph_dir, "time_series")
    if one_graph:
        path = os.path.join(ts_dir, f"adj_{graph_name}_t0.npz")
        if not os.path.exists(path):
            path = os.path.join(graph_dir, f"adj_{graph_name}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing graph file for {graph_name}: {path}")
        return sp.load_npz(path)

    adjs: List[sp.csr_matrix] = []
    for t in range(n_timesteps):
        path = os.path.join(ts_dir, f"adj_{graph_name}_t{t}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing time graph for {graph_name} t={t}: {path}")
        adjs.append(sp.load_npz(path))
    return adjs


def _tgcn_model_key(prefix: str, graph_name: str, one_graph: bool) -> str:
    if one_graph:
        return f"{prefix}TGCN_one_graph_{graph_name}"
    return f"{prefix}TGCN_{graph_name}"


def _predict_tgcn_scores(
    X_sc: np.ndarray,
    out_dir: str,
    graph_dir: str,
    y_name: str,
    seed: int,
    graph_name: str,
    prefix: str,
    one_graph: bool,
    device: str,
    gnn_cfg: Dict[str, Any],
) -> Tuple[str, np.ndarray]:
    model_key = _tgcn_model_key(prefix, graph_name, one_graph)
    ckpt_path = _checkpoint_path(out_dir, 2, y_name, seed, model_key)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    n_timesteps = X_sc.shape[1]
    model = TemporalGCNClassifier(
        input_dim=X_sc.shape[2],
        hidden_dim=int(gnn_cfg.get("hidden_dim", 64)),
        n_gcn_layers=int(gnn_cfg.get("n_gcn_layers", 2)),
        n_timesteps=n_timesteps,
        dropout=float(gnn_cfg.get("dropout", 0.1)),
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    adjs = _load_graph_adjs(graph_dir, graph_name, n_timesteps, one_graph)
    if isinstance(adjs, list):
        adj_t = [_adj_to_torch_sparse(adj, device) for adj in adjs]
    else:
        adj_t = _adj_to_torch_sparse(adjs, device)

    X_t = torch.FloatTensor(X_sc).to(device)
    if not torch.isfinite(X_t).all():
        X_t = torch.nan_to_num(X_t, nan=0.0, posinf=0.0, neginf=0.0)

    with torch.no_grad():
        scores = model.predict_proba(X_t, adj_t).detach().cpu().numpy()

    del model, X_t, adj_t
    if device == "cuda":
        torch.cuda.empty_cache()
    return model_key, scores


def _run_score_logit(
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    seed: int,
) -> Tuple[Pipeline, np.ndarray, np.ndarray]:
    clf = Pipeline(
        [
            ("sc", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    clf.fit(X_val, y_val)
    return clf, clf.predict_proba(X_val)[:, 1], clf.predict_proba(X_test)[:, 1]


def _run_score_xgb(
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    seed: int,
):
    import xgboost as xgb

    scale_pos = float((y_val == 0).sum()) / max(float((y_val == 1).sum()), 1.0)
    clf = xgb.XGBClassifier(
        n_estimators=120,
        learning_rate=0.03,
        max_depth=2,
        subsample=1.0,
        colsample_bytree=1.0,
        reg_lambda=5.0,
        min_child_weight=3.0,
        scale_pos_weight=scale_pos,
        use_label_encoder=False,
        eval_metric="logloss",
        verbosity=0,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_val, y_val)
    return clf, clf.predict_proba(X_val)[:, 1], clf.predict_proba(X_test)[:, 1]


def _logit_importance(clf: Pipeline, names: Sequence[str]) -> Dict[str, float]:
    inner = clf.named_steps["clf"]
    coef = inner.coef_[0]
    return {name: float(coef[i]) for i, name in enumerate(names)}


def _xgb_importance(clf, names: Sequence[str]) -> Dict[str, float]:
    try:
        score = clf.get_booster().get_score(importance_type="gain")
        out = {}
        for i, name in enumerate(names):
            out[name] = float(score.get(f"f{i}", 0.0))
        if any(v != 0.0 for v in out.values()):
            return out
    except Exception:
        pass
    try:
        imp = np.asarray(clf.feature_importances_, dtype=float)
        return {name: float(imp[i]) for i, name in enumerate(names)}
    except Exception:
        return {}


def _as_metric_row(
    result: Dict[str, Any],
    method: str,
    seed: int,
    y_name: str,
) -> Dict[str, Any]:
    row = {"task": 2, "outcome": y_name, "seed": seed, "method": method}
    for key in METRIC_KEYS:
        row[key] = result.get(f"{method}/{key}", np.nan)
    return row


def _save_predictions(
    out_dir: str,
    y_name: str,
    seed: int,
    file_stem: str,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    y_all: np.ndarray,
    columns: Dict[str, np.ndarray],
) -> str:
    rows = []
    for split, idxs in [("val", val_idx), ("test", test_idx)]:
        frame = pd.DataFrame(
            {
                "split": split,
                "node_index": idxs.astype(int),
                "y_true": y_all[idxs].astype(int),
            }
        )
        for name, values in columns.items():
            frame[name] = values[idxs]
        rows.append(frame)

    pred = pd.concat(rows, ignore_index=True)
    task_dir = os.path.join(out_dir, f"seed{seed}", f"task2_{y_name}")
    os.makedirs(task_dir, exist_ok=True)
    path = os.path.join(task_dir, f"{file_stem}_predictions.csv")
    pred.to_csv(path, index=False)
    return path


def _write_stack_summary(rows: List[Dict[str, Any]], out_dir: str, prefix: str) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, f"{prefix}tgcn_xgboost_stack_summary.csv")
    txt_path = os.path.join(out_dir, f"{prefix}tgcn_xgboost_stack_summary.txt")
    df.to_csv(csv_path, index=False)

    lines = [
        "TGCN + XGBoost STACK SUMMARY",
        "=" * 32,
        "",
        f"Per-seed rows: {csv_path}",
        "",
    ]
    grouped = df.groupby(["outcome", "method"], sort=True)
    for (outcome, method), sub in grouped:
        lines.append(f"{outcome} | {method} | n={len(sub)}")
        for key in METRIC_KEYS:
            vals = sub[key].dropna().astype(float)
            if len(vals) == 0:
                text = "nan"
            elif len(vals) == 1:
                text = f"{vals.iloc[0]:.4f}"
            else:
                text = f"{vals.mean():.4f} +/- {vals.std(ddof=1):.4f}"
            lines.append(f"  {key:<8s}: {text}")
        lines.append("")

    with open(txt_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\nSummary CSV  -> {csv_path}")
    print(f"Summary text -> {txt_path}")


def _short_graph_suffix(graphs: Sequence[str]) -> str:
    return "_".join(graphs)


def _stack_model_keys(
    prefix: str,
    graphs: Sequence[str],
    one_graph: bool,
    include_augmented_xgb: bool,
) -> List[str]:
    graph_suffix = _short_graph_suffix(graphs)
    one_graph_part = "one_graph_" if one_graph else ""
    keys = [
        f"{prefix}XGBoost_TGCN_{one_graph_part}score_logit_{graph_suffix}",
        f"{prefix}XGBoost_TGCN_{one_graph_part}score_xgb_{graph_suffix}",
    ]
    if include_augmented_xgb:
        keys.append(f"{prefix}XGBoost_TGCN_{one_graph_part}augmented_{graph_suffix}")
    return keys


def _stack_result_path(out_dir: str, y_name: str, seed: int, model_key: str) -> str:
    return os.path.join(out_dir, f"seed{seed}", f"task2_{y_name}", f"{model_key}.json")


def _load_cached_stack_rows(
    out_dir: str,
    y_name: str,
    seed: int,
    model_keys: Sequence[str],
) -> Optional[List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    from experiments.substance_onset import _load_model_result
    for model_key in model_keys:
        result = _load_model_result(out_dir, 2, y_name, seed, model_key)
        if result is None:
            return None
        rows.append(_as_metric_row(result, model_key, seed, y_name))
    return rows


def _load_existing_stack_rows(out_dir: str, z_only: bool) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    prefix = "Z_only_" if z_only else ""
    for root, _, files in os.walk(out_dir):
        task_dir = os.path.basename(root)
        seed_dir = os.path.basename(os.path.dirname(root))
        if not task_dir.startswith("task2_") or not seed_dir.startswith("seed"):
            continue
        try:
            seed = int(seed_dir.replace("seed", ""))
            y_name = task_dir.replace("task2_", "", 1)
        except Exception:
            continue
        for fname in files:
            if not fname.endswith(".json"):
                continue
            model_key = fname[:-5]
            if "XGBoost_TGCN" not in model_key:
                continue
            if z_only:
                if not model_key.startswith(prefix):
                    continue
            elif model_key.startswith("Z_only_"):
                continue
            with open(os.path.join(root, fname)) as f:
                result = json.load(f)
            rows.append(_as_metric_row(result, model_key, seed, y_name))
    return rows


def _evaluate_one(
    dataset: ABCDRealDataset,
    cfg: Dict[str, Any],
    out_dir: str,
    graph_dir: str,
    y_name: str,
    seed: int,
    graphs: Sequence[str],
    z_only: bool,
    one_graph: bool,
    include_augmented_xgb: bool,
    device: str,
) -> List[Dict[str, Any]]:
    prefix = "Z_only_" if z_only else ""
    graph_suffix = _short_graph_suffix(graphs)
    one_graph_part = "one_graph_" if one_graph else ""
    model_keys = _stack_model_keys(prefix, graphs, one_graph, include_augmented_xgb)
    cached_rows = _load_cached_stack_rows(out_dir, y_name, seed, model_keys)
    if cached_rows is not None:
        print(f"\nTask 2 | {y_name} | seed {seed}")
        print(f"  [resume] stack outputs cached ({len(cached_rows)} model file(s))")
        return cached_rows

    train_ratio = float(cfg["training"]["train_ratio"])
    val_ratio = float(cfg["training"]["val_ratio"])
    tr, val_idx, te = _load_or_create_splits(
        dataset, seed, train_ratio, val_ratio, out_dir
    )
    X_sc, y_all, feature_names = _prepare_task2_features(dataset, y_name, tr, z_only)
    y_val = y_all[val_idx]
    y_te = y_all[te]

    X_flat = X_sc.reshape(X_sc.shape[0], -1)

    print(f"\nTask 2 | {y_name} | seed {seed}")
    print(f"  Fitting XGBoost-temporal base model ...")
    xgb_base, xgb_test = _run_xgboost(X_flat[tr], y_all[tr], X_flat[te])
    xgb_val = xgb_base.predict_proba(X_flat[val_idx])[:, 1]
    xgb_all = np.empty(len(y_all), dtype=np.float32)
    xgb_all[tr] = xgb_base.predict_proba(X_flat[tr])[:, 1]
    xgb_all[val_idx] = xgb_val
    xgb_all[te] = xgb_test

    tgcn_scores: Dict[str, np.ndarray] = {}
    gnn_cfg = cfg.get("models", {}).get("gnn", {})
    for graph_name in graphs:
        model_key, scores = _predict_tgcn_scores(
            X_sc=X_sc,
            out_dir=out_dir,
            graph_dir=graph_dir,
            y_name=y_name,
            seed=seed,
            graph_name=graph_name,
            prefix=prefix,
            one_graph=one_graph,
            device=device,
            gnn_cfg=gnn_cfg,
        )
        tgcn_scores[graph_name] = scores
        auc = roc_auc_score(y_te, scores[te]) if len(np.unique(y_te)) > 1 else np.nan
        print(f"  Loaded {model_key:<35s} test AUC={auc:.3f}")

    score_feature_names = ["xgb_temporal"] + [f"tgcn_{g}" for g in graphs]
    score_all = np.column_stack([xgb_all] + [tgcn_scores[g] for g in graphs])
    score_val = score_all[val_idx]
    score_test = score_all[te]

    rows: List[Dict[str, Any]] = []
    prediction_columns: Dict[str, np.ndarray] = {
        "xgb_temporal": xgb_all,
        **{f"tgcn_{g}": tgcn_scores[g] for g in graphs},
    }

    logit_key = f"{prefix}XGBoost_TGCN_{one_graph_part}score_logit_{graph_suffix}"
    logit_clf, logit_val, logit_test = _run_score_logit(
        score_val, y_val, score_test, seed
    )
    logit_all = np.full(len(y_all), np.nan, dtype=np.float32)
    logit_all[val_idx] = logit_val
    logit_all[te] = logit_test
    prediction_columns[logit_key] = logit_all
    logit_result = _metrics(y_te, logit_test, logit_key)
    logit_result["feature_importance"] = _logit_importance(
        logit_clf, score_feature_names
    )
    logit_result["stack_features"] = score_feature_names
    logit_result["meta_train_split"] = "validation"
    logit_result["note"] = (
        "Score-level stacker: graph inputs are T-GCN risk scores, not embeddings."
    )
    _save_model_result(logit_result, out_dir, 2, y_name, seed, logit_key)
    rows.append(_as_metric_row(logit_result, logit_key, seed, y_name))
    print(f"  {logit_key:<55s} AUC={logit_result[f'{logit_key}/auc_roc']:.3f}")

    score_xgb_key = f"{prefix}XGBoost_TGCN_{one_graph_part}score_xgb_{graph_suffix}"
    score_xgb_clf, score_xgb_val, score_xgb_test = _run_score_xgb(
        score_val, y_val, score_test, seed
    )
    score_xgb_all = np.full(len(y_all), np.nan, dtype=np.float32)
    score_xgb_all[val_idx] = score_xgb_val
    score_xgb_all[te] = score_xgb_test
    prediction_columns[score_xgb_key] = score_xgb_all
    score_xgb_result = _metrics(y_te, score_xgb_test, score_xgb_key)
    score_xgb_result["feature_importance"] = _xgb_importance(
        score_xgb_clf, score_feature_names
    )
    score_xgb_result["stack_features"] = score_feature_names
    score_xgb_result["meta_train_split"] = "validation"
    score_xgb_result["note"] = (
        "Score-level stacker: graph inputs are T-GCN risk scores, not embeddings."
    )
    _save_model_result(score_xgb_result, out_dir, 2, y_name, seed, score_xgb_key)
    rows.append(_as_metric_row(score_xgb_result, score_xgb_key, seed, y_name))
    print(
        f"  {score_xgb_key:<55s} "
        f"AUC={score_xgb_result[f'{score_xgb_key}/auc_roc']:.3f}"
    )

    if include_augmented_xgb:
        aug_key = f"{prefix}XGBoost_TGCN_{one_graph_part}augmented_{graph_suffix}"
        graph_train = np.column_stack([tgcn_scores[g][tr] for g in graphs])
        graph_val = np.column_stack([tgcn_scores[g][val_idx] for g in graphs])
        graph_test = np.column_stack([tgcn_scores[g][te] for g in graphs])
        X_aug_train = np.column_stack([X_flat[tr], graph_train])
        X_aug_val = np.column_stack([X_flat[val_idx], graph_val])
        X_aug_test = np.column_stack([X_flat[te], graph_test])
        aug_clf, aug_test = _run_xgboost(X_aug_train, y_all[tr], X_aug_test)
        aug_val = aug_clf.predict_proba(X_aug_val)[:, 1]
        aug_all = np.full(len(y_all), np.nan, dtype=np.float32)
        aug_all[val_idx] = aug_val
        aug_all[te] = aug_test
        prediction_columns[aug_key] = aug_all

        flat_feature_names = [
            f"{fn}_t{t}" for t in range(X_sc.shape[1]) for fn in feature_names
        ]
        aug_feature_names = flat_feature_names + [f"tgcn_{g}" for g in graphs]
        aug_result = _metrics(y_te, aug_test, aug_key)
        raw_importance = _xgb_importance(aug_clf, aug_feature_names)
        graph_importance = {
            name: raw_importance.get(name, 0.0)
            for name in [f"tgcn_{g}" for g in graphs]
        }
        aug_result["feature_importance"] = raw_importance
        aug_result["feature_importance_graph_scores"] = graph_importance
        aug_result["top_feature_importance"] = dict(
            sorted(raw_importance.items(), key=lambda kv: abs(kv[1]), reverse=True)[:50]
        )
        aug_result["stack_features"] = [f"tgcn_{g}" for g in graphs]
        aug_result["note"] = (
            "Exploratory augmented XGBoost: train-node T-GCN scores are "
            "in-sample with respect to the saved T-GCN checkpoints."
        )
        _save_model_result(aug_result, out_dir, 2, y_name, seed, aug_key)
        rows.append(_as_metric_row(aug_result, aug_key, seed, y_name))
        print(f"  {aug_key:<55s} AUC={aug_result[f'{aug_key}/auc_roc']:.3f}")

    pred_stem = f"{prefix}XGBoost_TGCN_{one_graph_part}stack_{graph_suffix}"
    pred_path = _save_predictions(
        out_dir=out_dir,
        y_name=y_name,
        seed=seed,
        file_stem=pred_stem,
        val_idx=val_idx,
        test_idx=te,
        y_all=y_all,
        columns=prediction_columns,
    )
    print(f"  Predictions -> {pred_path}")
    return rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Task-2 XGBoost + saved T-GCN risk-score stacks."
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--data-path", default=_server_data_default())
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--graph-dir", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--y-cols", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--graphs", nargs="+", default=DEFAULT_GRAPHS)
    parser.add_argument("--z-only", action="store_true")
    parser.add_argument(
        "--one-graph",
        action="store_true",
        help="Use TGCN_one_graph_* checkpoints instead of dynamic TGCN_* checkpoints.",
    )
    parser.add_argument(
        "--include-augmented-xgb",
        action="store_true",
        help="Also train raw-feature XGBoost plus T-GCN score columns.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail immediately if any requested checkpoint or graph is missing.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Only refresh the stack summary from existing stack JSONs.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Use tests/real_format.csv, results/smoke_test, and smoke-test seeds.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = _load_config(args.config)

    if args.smoke_test:
        data_path = "tests/real_format.csv"
        out_dir = args.output_dir or "results/smoke_test"
        cfg["training"]["n_epochs"] = 3
        cfg["training"]["train_ratio"] = 0.70
        cfg["training"]["val_ratio"] = 0.15
        cfg.setdefault("abcd_data", {})["max_miss_frac"] = 0.9
        cfg.setdefault("abcd_data", {})["max_time"] = 6
        seeds = args.seeds or [0, 42]
    else:
        data_path = args.data_path
        out_dir = args.output_dir or cfg.get("output_dir", "results/substance_onset")
        seeds = args.seeds or list(cfg.get("seeds", SEEDS))

    summary_prefix = "Z_only_" if args.z_only else ""
    if args.summary_only:
        rows = _load_existing_stack_rows(out_dir, args.z_only)
        _write_stack_summary(rows, out_dir, summary_prefix)
        if not rows:
            raise SystemExit(f"No {'Z-only ' if args.z_only else ''}stack JSONs found in {out_dir}")
        return

    if not args.smoke_test and data_path is None:
        raise SystemExit("--data-path is required unless --smoke-test or --summary-only is used.")

    cfg["output_dir"] = out_dir
    y_cols = _requested_y_cols(args, cfg)
    graph_dir = args.graph_dir or _default_graph_dir(out_dir, cfg, args.z_only)
    device = _resolve_device(args.device)

    print("Task-2 XGBoost + T-GCN stacking")
    print(f"  Data       : {data_path}")
    print(f"  Output     : {out_dir}")
    print(f"  Graphs     : {graph_dir}")
    print(f"  Outcomes   : {', '.join(y_cols)}")
    print(f"  Seeds      : {', '.join(str(s) for s in seeds)}")
    print(f"  TGCN graphs: {', '.join(args.graphs)}")
    print(f"  Variant    : {'Z-only' if args.z_only else 'normal'}")
    print(f"  Checkpoint : {'TGCN_one_graph_*' if args.one_graph else 'TGCN_*'}")
    print(f"  Device     : {device}")

    dataset = _load_dataset(data_path, cfg, y_cols)
    all_rows: List[Dict[str, Any]] = []
    missing: List[str] = []

    for y_name in y_cols:
        if y_name not in dataset.y_dict:
            msg = f"Outcome not loaded: {y_name}"
            if args.strict:
                raise KeyError(msg)
            warnings.warn(msg)
            missing.append(msg)
            continue

        for seed in seeds:
            try:
                all_rows.extend(
                    _evaluate_one(
                        dataset=dataset,
                        cfg=cfg,
                        out_dir=out_dir,
                        graph_dir=graph_dir,
                        y_name=y_name,
                        seed=int(seed),
                        graphs=args.graphs,
                        z_only=args.z_only,
                        one_graph=args.one_graph,
                        include_augmented_xgb=args.include_augmented_xgb,
                        device=device,
                    )
                )
            except Exception as e:
                msg = f"{y_name} seed {seed}: {e}"
                if args.strict:
                    raise
                warnings.warn(msg)
                missing.append(msg)

    _write_stack_summary(all_rows, out_dir, summary_prefix)

    if missing:
        print("\nSkipped combinations:")
        for msg in missing:
            print(f"  - {msg}")

    if not all_rows:
        raise SystemExit("No stack results were produced.")


if __name__ == "__main__":
    main()
