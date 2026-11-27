"""
Substance-Use Onset Prediction — ABCD Study
============================================

Tasks
-----
Task 1 (cross-sectional): baseline features → final-wave outcome
Task 2 (longitudinal):    sessions 1…T-1   → final-wave outcome

Models
------
Task 1 : Elastic Net, Random Forest, XGBoost, MLP, GCN × 17 graphs
Task 2 : LSTM, GRU, XGBoost-temporal, T-GCN × 17 graphs

Feature importance
------------------
  - Elastic Net  : signed coefficients (|coef|, sorted)
  - Random Forest: sklearn feature_importances_
  - XGBoost      : SHAP values (TreeExplainer)
  - GCN / T-GCN  : gradient × input saliency, averaged over test nodes
                   (and timesteps for T-GCN) — see analysis/gnn_explainer.py

Time-series graphs
------------------
Each T-GCN variant receives a list of T-1 sparse adjacency matrices (one per
wave) so that social peer context varies across development.  GCN (Task 1)
uses only the graph built from baseline (t=0) features.

Resume support
--------------
Each model's result is saved as an individual JSON file:
    {out_dir}/seed{s}/task{t}_{y_name}/{model_key}.json

Before training, the runner checks whether this file exists; if so, it loads
and returns the cached result without re-running the model.  Delete the file
to force recomputation.

Results on TEST data only
-------------------------
Metrics use the held-out test labels. Global imputation and transductive
graph access use held-out covariates; see docs/PROTOCOL.md for limitations.
"""

from __future__ import annotations

import json
import hashlib
import os
import sys
import tempfile
import time
import warnings
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("JOBLIB_VERBOSITY", "0")

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              balanced_accuracy_score, f1_score)

from data.abcd_loader import ABCDRealDataset, ABCDDataConfig, impute_fold
from data.fiml import FIMLImputer
from experiments.build_graphs import (
    ID_COMBOS, KNN_KS, COS_DENSITIES, GRAPH_NAMES,
    load_graphs, load_time_graphs,
    build_all_graphs, build_time_graphs,
    save_graphs, graph_statistics, write_stats_summary,
)
from models.gnn import StaticGCN
from models.lstm_model import LSTMPredictor, GRUPredictor, TemporalGCNClassifier
from analysis.gnn_explainer import gcn_feature_importance, tgcn_feature_importance


SEEDS       = [0, 10, 20, 30, 40]
ALL_Y_VARS  = ["AlcoholSips_Ever", "Alcohol_Ever", "Marijuana_Ever", "Substance_Ever"]
_METRIC_KEYS = ("auc_roc", "auc_pr", "bal_acc", "f1_macro")


# ---------------------------------------------------------------------------
# Metrics / helpers
# ---------------------------------------------------------------------------

def _nan_metrics(prefix: str) -> Dict:
    return {f"{prefix}/{k}": float("nan") for k in _METRIC_KEYS}


def _metrics(y_true: np.ndarray, y_prob: np.ndarray, prefix: str = "") -> Dict:
    y_bin  = (y_prob >= 0.5).astype(int)
    y_true = y_true.astype(int)
    out: Dict[str, float] = {}
    if len(np.unique(y_true)) > 1:
        out["auc_roc"] = float(roc_auc_score(y_true, y_prob))
        out["auc_pr"]  = float(average_precision_score(y_true, y_prob))
    else:
        out["auc_roc"] = float("nan"); out["auc_pr"] = float("nan")
    out["bal_acc"]  = float(balanced_accuracy_score(y_true, y_bin))
    out["f1_macro"] = float(f1_score(y_true, y_bin, average="macro", zero_division=0))
    if prefix:
        out = {f"{prefix}/{k}": v for k, v in out.items()}
    return out


def _pos_weight(y: np.ndarray, device: str = "cpu") -> torch.Tensor:
    n_pos = max(float(y.sum()), 1)
    return torch.tensor(float(len(y) - n_pos) / n_pos).to(device)


def _adj_to_torch_sparse(adj: sp.csr_matrix, device: str) -> torch.Tensor:
    coo     = adj.tocoo()
    indices = torch.LongTensor(np.vstack([coo.row, coo.col])).to(device)
    values  = torch.FloatTensor(coo.data).to(device)
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class _EarlyStopping:
    def __init__(self, patience=200, min_epochs=50, delta=1e-5):
        self.patience = patience; self.min_epochs = min_epochs; self.delta = delta
        self.best_loss = float("inf"); self.best_state = None
        self.best_epoch = 0; self.counter = 0

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_loss < self.best_loss - self.delta:
            self.best_loss  = val_loss
            self.best_state = {k: v.detach().cpu().clone()
                               for k, v in model.state_dict().items()}
            self.best_epoch = epoch; self.counter = 0
        else:
            self.counter += 1
        return epoch >= self.min_epochs and self.counter >= self.patience

    def restore_best(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


# ---------------------------------------------------------------------------
# Feature importance for non-GNN models
# ---------------------------------------------------------------------------

def _elasticnet_importance(clf, feat_names: List[str]) -> Dict[str, float]:
    """Signed ElasticNet coefficient magnitudes, keyed by feature name."""
    try:
        inner = clf.named_steps["clf"] if hasattr(clf, "named_steps") else clf
        coef  = np.abs(inner.coef_[0]) if inner.coef_.ndim > 1 else np.abs(inner.coef_)
        return {feat_names[i]: float(coef[i]) for i in range(len(feat_names))}
    except Exception:
        return {}


def _rf_importance(clf, feat_names: List[str]) -> Dict[str, float]:
    """Random Forest mean decrease in impurity, keyed by feature name."""
    try:
        inner = clf.named_steps["clf"] if hasattr(clf, "named_steps") else clf
        imp   = inner.feature_importances_
        return {feat_names[i]: float(imp[i]) for i in range(len(feat_names))}
    except Exception:
        return {}


def _shap_xgb(clf, X_te: np.ndarray, feat_names: List[str]) -> Dict[str, float]:
    """SHAP TreeExplainer for XGBoost, robust to different shap versions."""
    try:
        import shap
        inner = clf.named_steps["clf"] if hasattr(clf, "named_steps") else clf
        explainer = shap.TreeExplainer(inner)
        sv = explainer.shap_values(X_te)

        # shap >= 0.40 may return an Explanation object
        if hasattr(sv, "values"):
            sv = sv.values

        # Binary classification may return list [neg_class, pos_class]
        if isinstance(sv, list):
            sv = sv[1] if len(sv) == 2 else sv[0]

        sv = np.array(sv, dtype=np.float32)

        # Multi-output shape (n_samples, n_features, n_classes) → take positive class
        if sv.ndim == 3:
            sv = sv[:, :, 1]

        imp = np.abs(sv).mean(axis=0)
        if imp.shape[0] != len(feat_names):
            return {}
        return {feat_names[i]: float(imp[i]) for i in range(len(feat_names))}
    except Exception as e:
        warnings.warn(f"[SHAP] XGBoost SHAP failed: {e}")
        return {}


# ---------------------------------------------------------------------------
# Baseline model runners
# ---------------------------------------------------------------------------

def _run_elasticnet(Xtr, ytr, Xte):
    clf = Pipeline([
        ("sc",  StandardScaler()),
        ("clf", LogisticRegressionCV(
            Cs=8, cv=4, max_iter=5000, class_weight="balanced",
            scoring="roc_auc", solver="saga",
            l1_ratios=[0.0, 0.5, 1.0], random_state=0, n_jobs=-1, verbose=0,
        )),
    ])
    clf.fit(Xtr, ytr)
    return clf, clf.predict_proba(Xte)[:, 1]


def _run_rf(Xtr, ytr, Xte, n_est=200, seed=0):
    clf = Pipeline([
        ("sc",  StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=n_est, class_weight="balanced",
            max_depth=10, n_jobs=-1, random_state=seed, verbose=0,
        )),
    ])
    clf.fit(Xtr, ytr)
    return clf, clf.predict_proba(Xte)[:, 1]


def _run_xgboost(Xtr, ytr, Xte):
    import xgboost as xgb
    scale_pos = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1)
    clf = xgb.XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos,
        use_label_encoder=False, verbosity=0, random_state=0, n_jobs=-1,
    )
    clf.fit(Xtr, ytr)
    return clf, clf.predict_proba(Xte)[:, 1]


def _run_mlp(Xtr, ytr, Xval, yval, Xte, n_epochs, patience, device, seed):
    torch.manual_seed(seed)
    F  = Xtr.shape[1]
    pw = _pos_weight(ytr, device)
    Xt = torch.FloatTensor(Xtr).to(device); yt  = torch.FloatTensor(ytr).to(device)
    Xv = torch.FloatTensor(Xval).to(device); ytv = torch.FloatTensor(yval).to(device)
    Xe = torch.FloatTensor(Xte).to(device)
    model = nn.Sequential(
        nn.Linear(F, 256), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(128, 1),
    ).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    es  = _EarlyStopping(patience=patience)
    for ep in range(n_epochs):
        model.train(); opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(
            model(Xt).squeeze(-1), yt, pos_weight=pw
        ).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = nn.functional.binary_cross_entropy_with_logits(
                model(Xv).squeeze(-1), ytv).item()
        if es.step(vl, model, ep): break
    es.restore_best(model)
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(Xe).squeeze(-1)).cpu().numpy()
    return model, prob


def _run_rnn(X_all, y_all, train_idx, val_idx, test_idx,
             model_cls, model_kw, n_epochs, patience, device, seed):
    torch.manual_seed(seed)
    pw = _pos_weight(y_all[train_idx], device)
    Xt = torch.FloatTensor(X_all).to(device)
    yt = torch.FloatTensor(y_all).to(device)
    model = model_cls(**model_kw).to(device)
    opt   = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    es    = _EarlyStopping(patience=patience)
    for ep in range(n_epochs):
        model.train(); opt.zero_grad()
        model.loss(Xt[train_idx], yt[train_idx], pos_weight=pw).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            vl = model.loss(Xt[val_idx], yt[val_idx]).item()
        if es.step(vl, model, ep): break
    es.restore_best(model)
    model.eval()
    return model, model.predict_proba(Xt[test_idx]).cpu().numpy()


def _run_gcn(X_all, y_all, adj_sparse, train_idx, val_idx, test_idx,
             n_epochs, patience, device, seed):
    torch.manual_seed(seed)
    N, F = X_all.shape
    pw   = _pos_weight(y_all[train_idx], device)
    Xt   = torch.FloatTensor(X_all).to(device)
    # Absolute last resort: clamp any non-finite values that slipped through
    # earlier numpy guards (NaN from FIMLImputer, INF from StandardScaler on
    # 0-variance features, etc.).  A single NaN in Xt → NaN loss → NaN grads
    # → NaN weights → all-NaN predictions.
    if not torch.isfinite(Xt).all():
        Xt = torch.nan_to_num(Xt, nan=0.0, posinf=0.0, neginf=0.0)
    yt   = torch.FloatTensor(y_all).to(device)
    adj  = _adj_to_torch_sparse(adj_sparse, device)

    model = StaticGCN(F, hidden_dim=64, output_dim=1, n_layers=2, dropout=0.1).to(device)
    opt   = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    es    = _EarlyStopping(patience=patience)

    for ep in range(n_epochs):
        model.train(); opt.zero_grad()
        logits = model(Xt, adj)
        nn.functional.binary_cross_entropy_with_logits(
            logits[train_idx], yt[train_idx], pos_weight=pw
        ).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            vl = nn.functional.binary_cross_entropy_with_logits(
                model(Xt, adj)[val_idx], yt[val_idx]).item()
        if es.step(vl, model, ep): break

    es.restore_best(model)
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(Xt, adj)[test_idx]).cpu().numpy()
    # Checkpoint saved by caller after _run_gcn returns
    return model, prob, adj


def _run_tgcn(X_all, y_all, adjs_sparse, train_idx, val_idx, test_idx,
              n_epochs, patience, device, seed):
    """
    T-GCN training.

    adjs_sparse : single sp.csr_matrix (same graph every step)
                  OR list of T-1 sp.csr_matrix (one per wave, for Task 2)
    """
    torch.manual_seed(seed)
    N, T, F = X_all.shape
    pw  = _pos_weight(y_all[train_idx], device)
    Xt  = torch.FloatTensor(X_all).to(device)
    if not torch.isfinite(Xt).all():
        Xt = torch.nan_to_num(Xt, nan=0.0, posinf=0.0, neginf=0.0)
    yt  = torch.FloatTensor(y_all).to(device)

    if isinstance(adjs_sparse, list):
        adj = [_adj_to_torch_sparse(a, device) for a in adjs_sparse]
    else:
        adj = _adj_to_torch_sparse(adjs_sparse, device)

    model = TemporalGCNClassifier(F, hidden_dim=64, n_gcn_layers=2,
                                   n_timesteps=T, dropout=0.1).to(device)
    opt   = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    es    = _EarlyStopping(patience=patience)

    for ep in range(n_epochs):
        model.train(); opt.zero_grad()
        logits = model(Xt, adj)
        # Training loss restricted to train_idx — test nodes participate in
        # message passing (transductive) but must not contribute to the loss.
        nn.functional.binary_cross_entropy_with_logits(
            logits[train_idx], yt[train_idx], pos_weight=pw
        ).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            vl = nn.functional.binary_cross_entropy_with_logits(
                model(Xt, adj)[val_idx], yt[val_idx]).item()
        if es.step(vl, model, ep): break

    es.restore_best(model)
    model.eval()
    with torch.no_grad():
        prob = model.predict_proba(Xt, adj)[test_idx].cpu().numpy()
    return model, prob, adj


# ---------------------------------------------------------------------------
# Per-model checkpoint: save and load individual model results
# ---------------------------------------------------------------------------

def _model_result_path(out_dir: str, task_id: int, y_name: str,
                        seed: int, model_key: str) -> str:
    """Individual JSON file per model per (task, outcome, seed)."""
    return os.path.join(
        out_dir, f"seed{seed}", f"task{task_id}_{y_name}", f"{model_key}.json"
    )


def _save_model_result(result: Dict, out_dir: str, task_id: int,
                        y_name: str, seed: int, model_key: str):
    path = _model_result_path(out_dir, task_id, y_name, seed, model_key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=os.path.dirname(path),
                                         suffix=".tmp", delete=False) as f:
            temp_path = f.name
            json.dump(result, f, indent=2,
                      default=lambda x: round(x, 6) if isinstance(x, float) else x)
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def _load_model_result(out_dir: str, task_id: int, y_name: str,
                        seed: int, model_key: str) -> Optional[Dict]:
    path = _model_result_path(out_dir, task_id, y_name, seed, model_key)
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            result = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(result, dict):
        return None
    metric_vals = [result.get(f"{model_key}/{key}") for key in _METRIC_KEYS]
    if any(not isinstance(v, (int, float)) or not np.isfinite(v) for v in metric_vals):
        return None
    return result


# ---------------------------------------------------------------------------
# GNN model checkpoints — save/load state dict so the explainer can be
# re-run without full retraining (delete the .json to trigger re-explain).
# ---------------------------------------------------------------------------

def _checkpoint_path(out_dir: str, task_id: int, y_name: str,
                     seed: int, model_key: str) -> str:
    return os.path.join(
        out_dir, f"seed{seed}", f"task{task_id}_{y_name}",
        f"{model_key}_checkpoint.pt"
    )


def _save_checkpoint(model: nn.Module, out_dir: str, task_id: int,
                     y_name: str, seed: int, model_key: str):
    path = _checkpoint_path(out_dir, task_id, y_name, seed, model_key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), suffix=".tmp", delete=False) as f:
            temp_path = f.name
            torch.save({"model_state_dict": model.state_dict()}, f)
        os.replace(temp_path, path)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def _load_checkpoint(model: nn.Module, out_dir: str, task_id: int,
                     y_name: str, seed: int, model_key: str,
                     device: str) -> bool:
    """Load state dict into an already-constructed model. Returns True if loaded."""
    path = _checkpoint_path(out_dir, task_id, y_name, seed, model_key)
    if not os.path.exists(path):
        return False
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return True


# ---------------------------------------------------------------------------
# Split persistence
# ---------------------------------------------------------------------------

def _load_or_create_splits(dataset, seed, train_ratio, val_ratio, out_dir):
    splits_dir = os.path.join(out_dir, "splits")
    os.makedirs(splits_dir, exist_ok=True)
    tr_str  = f"{train_ratio:.2f}".replace(".", "")
    val_str = f"{val_ratio:.2f}".replace(".", "")
    fname   = f"seed{seed}_train{tr_str}_val{val_str}.npz"
    path    = os.path.join(splits_dir, fname)
    N       = len(dataset)
    roster = hashlib.sha256(json.dumps(
        [str(x) for x in dataset.individual_ids], separators=(",", ":")
    ).encode()).hexdigest()
    if os.path.exists(path):
        d = np.load(path)
        if int(d["N"]) == N and str(d.get("roster_sha256", "")) == roster:
            tr, val, te = d["train"], d["val"], d["test"]
            print(f"  [Splits] Loaded {fname}  "
                  f"(train={len(tr)}, val={len(val)}, test={len(te)})")
            return tr, val, te
        print(f"  [Splits] Participant roster changed in {fname} — regenerating")
    splits = dataset.get_splits(train_ratio=train_ratio,
                                val_ratio=val_ratio, seed=seed, stratify=True)
    tr  = splits["train"].numpy()
    val = splits["val"].numpy()
    te  = splits["test"].numpy()
    np.savez(path, train=tr, val=val, test=te, N=N, roster_sha256=roster, seed=np.int64(seed),
             train_ratio=np.float64(train_ratio), val_ratio=np.float64(val_ratio))
    print(f"  [Splits] Created {fname}  "
          f"(train={len(tr)}, val={len(val)}, test={len(te)})")
    return tr, val, te


# ---------------------------------------------------------------------------
# Main per-seed runner
# ---------------------------------------------------------------------------

def _run_one(
    task_id:     int,
    y_name:      str,
    seed:        int,
    dataset:     ABCDRealDataset,
    graphs:      Dict[str, sp.csr_matrix],          # static (Task 1 GCN)
    time_graphs: Dict[str, List[sp.csr_matrix]],    # time-series (Task 2 T-GCN)
    cfg:         Dict[str, Any],
) -> Dict[str, Dict]:
    np.random.seed(seed); torch.manual_seed(seed)

    device   = cfg["training"]["device"]
    n_epochs = cfg["training"]["n_epochs"]
    patience = cfg["training"].get("patience", 200)
    data_cfg = dataset.config
    out_dir  = cfg["output_dir"]

    if task_id == 1:
        X_tensor, y_tensor = dataset.get_task1_data(y_name)
    else:
        X_tensor, y_tensor = dataset.get_task2_data(y_name)

    y_all = y_tensor.numpy()

    tr, val_idx, te = _load_or_create_splits(
        dataset, seed=seed,
        train_ratio=cfg["training"]["train_ratio"],
        val_ratio=cfg["training"]["val_ratio"],
        out_dir=out_dir,
    )
    y_te     = y_all[te]
    z_only = bool(cfg.get("z_only", False))
    model_prefix = "Z_only_" if z_only else ""

    feat_all_full = dataset.feature_names   # full F features (Z + demo)
    demo_mask_full = dataset.demo_feature_mask
    if z_only:
        z_idx = np.where(~demo_mask_full)[0]
        feat_all = [feat_all_full[i] for i in z_idx]
        demo_mask = np.zeros(len(z_idx), dtype=bool)
    else:
        z_idx = None
        feat_all = feat_all_full
        demo_mask = demo_mask_full

    # ── Fold-specific FIML imputation for Z-features ─────────────────────
    if task_id == 1:
        X_task1_raw = dataset._X_raw[:, 0, :]
        if z_only:
            X_task1_raw = X_task1_raw[:, z_idx]
        X_tr_raw = X_task1_raw[tr]
        X_te_raw = X_task1_raw[te]
        X_val_raw = X_task1_raw[val_idx]
        X_tr_cs, X_te_cs, keep_cs = impute_fold(
            X_tr_raw, X_te_raw,
            max_miss_frac=data_cfg.max_miss_frac,
            demo_mask=demo_mask,
        )
        # Fit imputer on training to transform validation
        _imp_val = FIMLImputer()
        z_keep_mask_cs = ~demo_mask[keep_cs]
        d_keep_mask_cs =  demo_mask[keep_cs]
        z_keep   = keep_cs[z_keep_mask_cs]
        _imp_val.fit(X_tr_raw[:, z_keep])
        X_val_cs = X_val_raw[:, keep_cs].copy().astype(np.float32)
        X_val_cs[:, z_keep_mask_cs] = _imp_val.transform(X_val_raw[:, z_keep])
        # Fill NaN in demo columns of validation set with training mean
        if d_keep_mask_cs.any():
            d_pos_cs = np.where(d_keep_mask_cs)[0]
            for j, col_pos in enumerate(d_pos_cs):
                col_mean = float(np.nanmean(X_tr_cs[:, col_pos]))
                if np.isnan(col_mean):
                    col_mean = 0.0
                nan_rows = np.isnan(X_val_cs[:, col_pos])
                if nan_rows.any():
                    X_val_cs[nan_rows, col_pos] = col_mean
        feat_cs  = [feat_all[i] for i in keep_cs]
    else:
        X_np    = X_tensor.numpy()    # (N, T-1, F)
        if z_only:
            X_np = X_np[:, :, z_idx]
        N_t, T2, F_t = X_np.shape
        # Use nanmean/nanstd so that demographic columns with residual NaN do
        # not propagate NaN into the entire normalised matrix.
        train_flat = X_np[tr].reshape(-1, F_t)
        train_mean = np.nanmean(train_flat, axis=0)
        train_std  = np.nanstd(train_flat, axis=0)
        train_std[train_std == 0] = 1.0
        train_mean = np.where(~np.isfinite(train_mean), 0.0, train_mean)
        X_sc = (X_np - train_mean) / train_std
        # Fill any residual NaN/INF (all-wave-missing columns) with 0 (= mean after scale)
        if not np.isfinite(X_sc).all():
            X_sc = np.where(~np.isfinite(X_sc), 0.0, X_sc)
        feat_cs = feat_all

    # ── GCN full-graph features (Task 1 only) ────────────────────────────
    if task_id == 1:
        # Reuse the globally FIML-imputed baseline from the preprocessing cache
        # rather than re-running FIML per fold.  Imputation is unsupervised (no
        # labels used), so pre-computing it is valid.  Global FIML on all N is
        # also far better-conditioned than per-fold FIML on ~70% N, eliminating
        # the ill-conditioned-matrix NaN/INF that plagued per-fold imputation.
        # The GCN sees all N nodes during message passing anyway, so this
        # introduces no additional leakage beyond what is already inherent to GCN.
        X_gcn_source = dataset.X_cross.numpy()
        if z_only:
            X_gcn_source = X_gcn_source[:, z_idx]
        X_gcn_all = X_gcn_source[:, keep_cs].copy()  # (N, F_kept)
        # Fill residual NaN in demo columns for individuals with no baseline demo data
        if not np.isfinite(X_gcn_all).all():
            for col_pos in range(X_gcn_all.shape[1]):
                bad_rows = ~np.isfinite(X_gcn_all[:, col_pos])
                if not bad_rows.any():
                    continue
                col_mean = float(np.nanmean(X_gcn_all[tr, col_pos]))
                X_gcn_all[bad_rows, col_pos] = col_mean if np.isfinite(col_mean) else 0.0
        sc_gcn    = StandardScaler().fit(X_gcn_all[tr])
        X_gcn_all = sc_gcn.transform(X_gcn_all)
        if not np.isfinite(X_gcn_all).all():
            X_gcn_all = np.nan_to_num(X_gcn_all, nan=0.0, posinf=0.0, neginf=0.0)

    def _log(tag, r, prefix=""):
        auc = r.get(f"{tag}/auc_roc", float("nan"))
        status = f"AUC={auc:.3f}" if not np.isnan(auc) else "NaN (failed)"
        print(f"    {prefix}{tag:<35s}  {status}", flush=True)

    results: Dict[str, Dict] = {}
    run_task2_baselines = bool(cfg.get("run_task2_baselines", True))

    # ── Per-model runner with resume check ───────────────────────────────
    def _maybe_run(model_key: str, run_fn):
        """Check cache; if cached, return it; otherwise run_fn() and cache."""
        cached = _load_model_result(out_dir, task_id, y_name, seed, model_key)
        if cached is not None:
            print(f"    [resume] {model_key:<35s}  (cached)", flush=True)
            return cached
        r = run_fn()
        _save_model_result(r, out_dir, task_id, y_name, seed, model_key)
        return r

    # =========================================================================
    # CPU thread: sklearn / XGBoost
    # =========================================================================
    from concurrent.futures import ThreadPoolExecutor

    def _cpu_stream() -> Dict:
        r: Dict = {}
        if task_id == 1:
            en_tag = f"{model_prefix}ElasticNet"
            def _en(tag=en_tag):
                try:
                    clf, p = _run_elasticnet(X_tr_cs, y_all[tr], X_te_cs)
                    m = _metrics(y_te, p, tag)
                    m["feature_importance"] = _elasticnet_importance(clf, feat_cs)
                    return m
                except Exception as e:
                    warnings.warn(f"{tag} failed: {e}")
                    return _nan_metrics(tag)
            r[en_tag] = _maybe_run(en_tag, _en)
            _log(en_tag, r[en_tag], "[CPU] ")

            rf_tag = f"{model_prefix}RandomForest"
            def _rf(tag=rf_tag):
                try:
                    clf, p = _run_rf(X_tr_cs, y_all[tr], X_te_cs, seed=seed)
                    m = _metrics(y_te, p, tag)
                    m["feature_importance"] = _rf_importance(clf, feat_cs)
                    return m
                except Exception as e:
                    warnings.warn(f"{tag} failed: {e}")
                    return _nan_metrics(tag)
            r[rf_tag] = _maybe_run(rf_tag, _rf)
            _log(rf_tag, r[rf_tag], "[CPU] ")

            xgb_tag = f"{model_prefix}XGBoost"
            def _xgb(tag=xgb_tag):
                try:
                    clf, p = _run_xgboost(X_tr_cs, y_all[tr], X_te_cs)
                    m = _metrics(y_te, p, tag)
                    m["feature_importance"] = _shap_xgb(clf, X_te_cs, feat_cs)
                    return m
                except Exception as e:
                    warnings.warn(f"{tag} failed: {e}")
                    return _nan_metrics(tag)
            r[xgb_tag] = _maybe_run(xgb_tag, _xgb)
            _log(xgb_tag, r[xgb_tag], "[CPU] ")
        else:
            if not run_task2_baselines:
                return r
            xgb_t_tag = f"{model_prefix}XGBoost-temporal"
            def _xgb_t(tag=xgb_t_tag):
                try:
                    X_flat_tr = X_sc[tr].reshape(len(tr), -1)
                    X_flat_te = X_sc[te].reshape(len(te), -1)
                    clf, p = _run_xgboost(X_flat_tr, y_all[tr], X_flat_te)
                    m = _metrics(y_te, p, tag)
                    # Feature importance: average over timesteps
                    flat_names = [f"{fn}_t{t}" for t in range(T2) for fn in feat_cs]
                    m["feature_importance"] = _shap_xgb(clf, X_flat_te, flat_names)
                    return m
                except Exception as e:
                    warnings.warn(f"{tag} failed: {e}")
                    return _nan_metrics(tag)
            r[xgb_t_tag] = _maybe_run(xgb_t_tag, _xgb_t)
            _log(xgb_t_tag, r[xgb_t_tag], "[CPU] ")
        return r

    # =========================================================================
    # GPU thread: MLP, LSTM/GRU, GCN, T-GCN
    # =========================================================================

    def _gpu_stream() -> Dict:
        r: Dict = {}
        if task_id == 1:
            mlp_tag = f"{model_prefix}MLP"
            def _mlp(tag=mlp_tag):
                try:
                    _, p = _run_mlp(
                        X_tr_cs, y_all[tr].astype(np.float32),
                        X_val_cs, y_all[val_idx].astype(np.float32),
                        X_te_cs, n_epochs=n_epochs, patience=patience,
                        device=device, seed=seed,
                    )
                    return _metrics(y_te, p, tag)
                except Exception as e:
                    warnings.warn(f"{tag} failed: {e}")
                    return _nan_metrics(tag)
            r[mlp_tag] = _maybe_run(mlp_tag, _mlp)
            _log(mlp_tag, r[mlp_tag], "[GPU] ")

            gcn_graph_names = cfg.get("run_gcn_graphs")
            if gcn_graph_names:
                missing = [g for g in gcn_graph_names if g not in graphs]
                if missing:
                    warnings.warn(f"Requested GCN graph(s) missing: {missing}")
                gcn_items = [(g, graphs[g]) for g in gcn_graph_names if g in graphs]
            else:
                gcn_items = list(graphs.items())

            for gname, adj in gcn_items:
                tag = f"{model_prefix}GCN_{gname}"
                def _gcn_run(adj=adj, tag=tag):
                    # Resume: JSON cached
                    cached = _load_model_result(out_dir, task_id, y_name, seed, tag)
                    if cached is not None:
                        return cached
                    F_ = X_gcn_all.shape[1]
                    model = StaticGCN(F_, hidden_dim=64, output_dim=1,
                                      n_layers=2, dropout=0.1).to(device)
                    # Resume: checkpoint exists → skip training, re-run explainer
                    ckpt_loaded = _load_checkpoint(
                        model, out_dir, task_id, y_name, seed, tag, device)
                    try:
                        if ckpt_loaded:
                            adj_t = _adj_to_torch_sparse(adj, device)
                            with torch.no_grad():
                                Xt_g = torch.FloatTensor(X_gcn_all).to(device)
                                if not torch.isfinite(Xt_g).all():
                                    Xt_g = torch.nan_to_num(
                                        Xt_g, nan=0.0, posinf=0.0, neginf=0.0)
                                prob = torch.sigmoid(
                                    model(Xt_g, adj_t)[te]).cpu().numpy()
                        else:
                            model, prob, _ = _run_gcn(
                                X_gcn_all, y_all.astype(np.float32), adj,
                                tr, val_idx, te,
                                n_epochs=n_epochs, patience=patience,
                                device=device, seed=seed,
                            )
                            _save_checkpoint(
                                model, out_dir, task_id, y_name, seed, tag)
                        m = _metrics(y_te, prob, tag)
                        m["feature_importance"] = gcn_feature_importance(
                            model, X_gcn_all, adj, te, feat_cs, device
                        )
                        _save_model_result(m, out_dir, task_id, y_name, seed, tag)
                        return m
                    except Exception as e:
                        warnings.warn(f"{tag} failed: {e}")
                        return _nan_metrics(tag)
                # Use _maybe_run only for the log; actual resume handled inside
                r[tag] = _gcn_run()
                _log(tag, r[tag], "[GPU] ")

        else:
            F_in = X_sc.shape[2]
            if run_task2_baselines:
                for rnn_name, cls_ in [("LSTM", LSTMPredictor), ("GRU", GRUPredictor)]:
                    tag = f"{model_prefix}{rnn_name}"
                    def _rnn_run(tag=tag, cls_=cls_):
                        try:
                            _, p = _run_rnn(
                                X_sc, y_all.astype(np.float32), tr, val_idx, te,
                                model_cls=cls_,
                                model_kw=dict(input_dim=F_in, hidden_dim=128,
                                              n_layers=2, dropout=0.2),
                                n_epochs=n_epochs, patience=patience,
                                device=device, seed=seed,
                            )
                            return _metrics(y_te, p, tag)
                        except Exception as e:
                            warnings.warn(f"{tag} failed: {e}")
                            return _nan_metrics(tag)
                    r[tag] = _maybe_run(tag, _rnn_run)
                    _log(tag, r[tag], "[GPU] ")

            tgcn_graph_names = cfg.get("run_tgcn_graphs")
            if tgcn_graph_names:
                missing = [g for g in tgcn_graph_names if g not in time_graphs]
                if missing:
                    warnings.warn(f"Requested T-GCN graph(s) missing: {missing}")
                tgcn_items = [(g, time_graphs[g]) for g in tgcn_graph_names if g in time_graphs]
            else:
                tgcn_items = list(time_graphs.items())
            run_dynamic = bool(cfg.get("run_tgcn_dynamic", True))
            run_one_graph = bool(cfg.get("run_tgcn_one_graph", True))

            for gname, tg in tgcn_items:
                tgcn_variants = []
                if run_dynamic:
                    tgcn_variants.append((f"{model_prefix}TGCN_{gname}", tg[:T2]))
                if run_one_graph:
                    tgcn_variants.append((f"{model_prefix}TGCN_one_graph_{gname}", tg[0]))
                for tag, adjs_for_run in tgcn_variants:
                    def _tgcn_run(adjs_for_run=adjs_for_run, tag=tag):
                        # Resume: JSON cached
                        cached = _load_model_result(out_dir, task_id, y_name, seed, tag)
                        if cached is not None:
                            return cached
                        T2_ = X_sc.shape[1]; F_ = X_sc.shape[2]
                        model = TemporalGCNClassifier(
                            F_, hidden_dim=64, n_gcn_layers=2,
                            n_timesteps=T2_, dropout=0.1).to(device)
                        # Resume: checkpoint exists → skip training, re-run explainer
                        ckpt_loaded = _load_checkpoint(
                            model, out_dir, task_id, y_name, seed, tag, device)
                        try:
                            if isinstance(adjs_for_run, list):
                                adj_torch = [_adj_to_torch_sparse(a, device)
                                             for a in adjs_for_run]
                            else:
                                adj_torch = _adj_to_torch_sparse(adjs_for_run, device)
                            if ckpt_loaded:
                                Xt_g = torch.FloatTensor(X_sc).to(device)
                                if not torch.isfinite(Xt_g).all():
                                    Xt_g = torch.nan_to_num(
                                        Xt_g, nan=0.0, posinf=0.0, neginf=0.0)
                                with torch.no_grad():
                                    prob = model.predict_proba(
                                        Xt_g, adj_torch)[te].cpu().numpy()
                            else:
                                # T-GCN sees T=9 timesteps per epoch (vs 1 for GCN),
                                # so it receives 9× the gradient signal per epoch.
                                # Previous TGCN: Use a proportionally smaller budget to avoid
                                # running 9× longer than GCN for no quality gain. T-GCN stays the same.
                                tgcn_epochs   = n_epochs # max(n_epochs   // 3, 100)
                                tgcn_patience = patience # max(patience   // 4,  25)
                                model, prob, _ = _run_tgcn(
                                    X_sc, y_all.astype(np.float32), adjs_for_run,
                                    tr, val_idx, te,
                                    n_epochs=tgcn_epochs, patience=tgcn_patience,
                                    device=device, seed=seed,
                                )
                                _save_checkpoint(
                                    model, out_dir, task_id, y_name, seed, tag)
                            m = _metrics(y_te, prob, tag)
                            m["feature_importance"] = tgcn_feature_importance(
                                model, X_sc, adjs_for_run, te, feat_cs, device
                            )
                            _save_model_result(m, out_dir, task_id, y_name, seed, tag)
                            return m
                        except Exception as e:
                            warnings.warn(f"{tag} failed: {e}")
                            return _nan_metrics(tag)
                    r[tag] = _tgcn_run()
                    _log(tag, r[tag], "[GPU] ")
        return r

    print(f"  [Parallel] CPU ↔ GPU streams running concurrently", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        cpu_future = pool.submit(_cpu_stream)
        gpu_future = pool.submit(_gpu_stream)
        results.update(gpu_future.result())
        results.update(cpu_future.result())

    return results


# ---------------------------------------------------------------------------
# Aggregate per-seed JSONs → combined seed JSON
# ---------------------------------------------------------------------------

def _save_seed_results(results, task_id, y_name, seed, out_dir):
    fname = os.path.join(out_dir, f"seed{seed}", f"task{task_id}_{y_name}.json")
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    with open(fname, "w") as f:
        json.dump(results, f, indent=2,
                  default=lambda x: round(x, 6) if isinstance(x, float) else x)


# ---------------------------------------------------------------------------
# Feature importance summary (averaged across seeds)
# ---------------------------------------------------------------------------

def _aggregate_feature_importance(
    all_results: Dict,
    seeds:       List[int],
    y_vars:      List[str],
    tasks:       List[int],
    out_dir:     str,
):
    """
    Average feature importance across seeds and write to
    {out_dir}/feature_importance_{task}_{y_name}.json
    """
    from analysis.gnn_explainer import top_k_features, domain_importance

    for task_id in tasks:
        for y_name in y_vars:
            # Collect all model×feature importance dicts
            model_imp: Dict[str, Dict[str, List[float]]] = defaultdict(
                lambda: defaultdict(list)
            )
            for seed in seeds:
                k = (task_id, y_name, seed)
                for model, res in all_results.get(k, {}).items():
                    fi = res.get("feature_importance", {})
                    for feat, val in fi.items():
                        model_imp[model][feat].append(val)

            if not model_imp:
                continue

            summary = {}
            for model, feat_lists in model_imp.items():
                avg = {feat: float(np.mean(vals))
                       for feat, vals in feat_lists.items() if vals}
                avg_sorted = dict(sorted(avg.items(), key=lambda x: -x[1]))
                summary[model] = {
                    "top_15_features": top_k_features(avg_sorted, k=15),
                    "domain_importance": domain_importance(avg_sorted),
                    "all_features": avg_sorted,
                }

            path = os.path.join(out_dir,
                                 f"feature_importance_task{task_id}_{y_name}.json")
            with open(path, "w") as f:
                json.dump(summary, f, indent=2,
                          default=lambda x: round(x, 6) if isinstance(x, float) else x)
            print(f"  Feature importance → {path}")


# ---------------------------------------------------------------------------
# Summary text file
# ---------------------------------------------------------------------------

def _write_summary(all_results, seeds, y_vars, tasks, out_dir,
                   metric_keys=_METRIC_KEYS):
    lines = ["SUBSTANCE ONSET PREDICTION — SUMMARY ACROSS SEEDS",
             "=" * 60, f"Seeds: {seeds}", f"Outcomes: {y_vars}", ""]
    for task_id in tasks:
        lines += [f"{'─'*60}",
                  f"TASK {task_id} ({'Baseline→Latest' if task_id==1 else 'Sequential→Latest'})", ""]
        for y_name in y_vars:
            lines += [f"  Outcome: {y_name}"]
            models_seen: set = set()
            for seed in seeds:
                k = (task_id, y_name, seed)
                if k in all_results:
                    models_seen.update(all_results[k].keys())
            models_seen = sorted(models_seen)
            header = f"  {'Model':<40s}" + "".join(f"  {mk:<15s}" for mk in metric_keys)
            lines.append(header)
            lines.append("  " + "-" * (40 + 17 * len(metric_keys)))
            for model in models_seen:
                row = f"  {model:<40s}"
                for mk in metric_keys:
                    full_key = f"{model}/{mk}"
                    vals = [
                        all_results.get((task_id, y_name, seed), {})
                              .get(model, {}).get(full_key, float("nan"))
                        for seed in seeds
                    ]
                    vals = [v for v in vals if not np.isnan(v)]
                    if vals:
                        sd = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
                        row += f"  {np.mean(vals):.3f}±{sd:.3f}   "
                    else:
                        row += f"  {'N/A':<15s}"
                lines.append(row)
            lines.append("")

    summary_path = os.path.join(out_dir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\nSummary → {summary_path}")


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_substance_onset(cfg: Dict[str, Any], data_path: str):
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    run_y_vars = cfg.get("run_y_cols", ALL_Y_VARS)
    run_seeds  = cfg.get("seeds",      SEEDS)
    run_tasks  = cfg.get("tasks",      [1, 2])

    print("\n=== Loading ABCD dataset ===")
    data_kw  = cfg.get("abcd_data", {})
    data_cfg = ABCDDataConfig(**{k: v for k, v in data_kw.items()
                                  if k in ABCDDataConfig.__dataclass_fields__})
    data_cfg.graph_method = "none"
    dataset = ABCDRealDataset(data_path, config=data_cfg)
    dataset.summary()

    print("\n=== Creating / verifying splits ===")
    for _s in run_seeds:
        _load_or_create_splits(
            dataset, seed=_s,
            train_ratio=cfg["training"]["train_ratio"],
            val_ratio=cfg["training"]["val_ratio"],
            out_dir=out_dir,
        )

    # ── Graphs ───────────────────────────────────────────────────────────────
    # Static graphs (adj_{name}.npz) for Task 1 equal the time-series t=0
    # graphs (adj_{name}_t0.npz) — both use wave-1 features/IDs.
    # Build order: time-series first (needed for Task 2 and as t=0 source for
    # Task 1), then derive/load static from t=0.  This avoids ever building
    # static graphs separately when time-series graphs already exist or will
    # be built in the same run.
    graph_dir = cfg.get("graph_dir", os.path.join(out_dir, "graphs"))
    z_only_graphs = bool(cfg.get("z_only", False))
    tg_dir    = os.path.join(graph_dir, "time_series")
    T_data    = dataset.n_timesteps
    T2        = T_data - 1    # Task 2 uses T-1 waves as input

    def _ts_t0_complete():
        return os.path.isdir(tg_dir) and all(
            os.path.exists(os.path.join(tg_dir, f"adj_{gn}_t0.npz"))
            for gn in GRAPH_NAMES
        )

    # ── Time-series graphs (Task 2 T-GCN, and t=0 reused for Task 1) ─────
    if 2 in run_tasks:
        print(f"\n=== Time-series graphs (T={T_data}) — loading/building as needed ===")
        time_graphs = load_time_graphs(tg_dir, T_data)
        if len(time_graphs) < len(GRAPH_NAMES):
            missing = len(GRAPH_NAMES) - len(time_graphs)
            print(f"  {missing} variant(s) missing — building now …")
            time_graphs = build_time_graphs(dataset, tg_dir, z_only=z_only_graphs)
    else:
        time_graphs = {}

    # ── Static graphs for Task 1 ─────────────────────────────────────────
    # Priority: (1) existing static files, (2) t=0 from time-series,
    # (3) build fresh (only when Task 1 alone and no time-series yet).
    _static_files_exist = os.path.isdir(graph_dir) and all(
        os.path.exists(os.path.join(graph_dir, f"adj_{gn}.npz"))
        for gn in GRAPH_NAMES
    )
    if 1 in run_tasks:
        if _static_files_exist:
            print(f"\n=== Static graphs already built — loading from {graph_dir} ===")
            graphs = load_graphs(graph_dir)
        elif _ts_t0_complete():
            print(f"\n=== Task-1 graphs: loading from time-series t=0 ===")
            graphs = {
                gn: sp.load_npz(os.path.join(tg_dir, f"adj_{gn}_t0.npz"))
                for gn in GRAPH_NAMES
            }
            save_graphs(graphs, graph_dir)   # cache for future runs
        else:
            # Task 1 only, no time-series — build baseline graphs directly.
            print(f"\n=== Building static graphs (Task 1 only, no time-series) ===")
            graphs = build_all_graphs(dataset, cfg, z_only=z_only_graphs)
            save_graphs(graphs, graph_dir)
    else:
        graphs = {}

    # ── Graph statistics (computed once; skipped if .txt already exists) ──
    stats_path = os.path.join(graph_dir, "graph_stats_summary.txt")
    if not os.path.exists(stats_path):
        print("\n=== Graph statistics ===")
        all_stats = []
        for gname, adj in graphs.items():
            s = graph_statistics(adj, gname)
            all_stats.append(s)
            print(f"  {gname}: E={s['n_edges']} deg={s['mean_degree']:.1f}")
        write_stats_summary(all_stats, graph_dir)

    # ── Time-series graph stats docx (computed once) ──────────────────────
    ts_docx = os.path.join(graph_dir, "graph_time_stats.docx")
    if time_graphs and not os.path.exists(ts_docx):
        from experiments.build_graphs import write_time_stats_docx
        write_time_stats_docx(time_graphs, graph_dir)

    # ── Main experiment loop ──────────────────────────────────────────────
    all_results: Dict = {}

    for task_id in run_tasks:
        for y_name in run_y_vars:
            if y_name not in dataset.y_dict:
                print(f"Skipping {y_name} – not in dataset.")
                continue
            print(f"\n{'='*60}\nTASK {task_id}  |  Y = {y_name}\n{'='*60}")

            for seed in run_seeds:
                print(f"\n  ── seed {seed} ──")
                res = _run_one(
                    task_id=task_id, y_name=y_name, seed=seed,
                    dataset=dataset, graphs=graphs,
                    time_graphs=time_graphs, cfg=cfg,
                )
                all_results[(task_id, y_name, seed)] = res
                if not cfg.get("skip_seed_aggregate", False):
                    _save_seed_results(res, task_id, y_name, seed, out_dir)
                    print(f"  Saved seed {seed} → "
                          f"{out_dir}/seed{seed}/task{task_id}_{y_name}.json")
                else:
                    print(f"  Seed {seed} aggregate JSON skipped; per-model JSONs saved.")

    # ── Summary ───────────────────────────────────────────────────────────
    if not cfg.get("skip_final_summary", False):
        _write_summary(all_results, run_seeds, run_y_vars, run_tasks, out_dir)
        _aggregate_feature_importance(
            all_results, run_seeds, run_y_vars, run_tasks, out_dir
        )

        # Generate Word summary document
        try:
            from utils.result_docx import generate_summary_docx
            docx_path = os.path.join(out_dir, "summary_results.docx")
            generate_summary_docx(all_results, run_seeds, run_y_vars,
                                  run_tasks, out_dir, docx_path)
        except Exception as e:
            warnings.warn(f"Word summary failed: {e}")
    else:
        print("\nSummary aggregation skipped for this process.")

    # Quick AUC-ROC printout
    print("\n" + "="*60 + "\nSUMMARY (AUC-ROC)\n" + "="*60)
    for task_id in run_tasks:
        print(f"\nTask {task_id}:")
        for y_name in run_y_vars:
            vals_per_model: Dict[str, List[float]] = defaultdict(list)
            for seed in run_seeds:
                for model, m in all_results.get((task_id, y_name, seed), {}).items():
                    v = m.get(f"{model}/auc_roc", float("nan"))
                    if not np.isnan(v):
                        vals_per_model[model].append(v)
            if vals_per_model:
                best = max(vals_per_model, key=lambda m: np.mean(vals_per_model[m]))
                mu   = np.mean(vals_per_model[best])
                sd   = np.std(vals_per_model[best])
                print(f"  {y_name:<25s}  best={best:<35s}  {mu:.3f}±{sd:.3f}")

    return all_results
