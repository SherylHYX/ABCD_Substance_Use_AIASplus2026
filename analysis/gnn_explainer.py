"""
Population-level GNN feature importance for GCN and T-GCN.

Method: gradient × input saliency
----------------------------------
For each test node n, compute:

    saliency[n, f] = |∂L/∂X[n,f]| × |X[n,f]|

where L = Σ_{n ∈ test} logit[n].

Then average over all test nodes (and over timesteps for T-GCN):

    importance[f] = mean_n( saliency[n, f] )

This is a *population-level* importance: we aggregate across the full test
set rather than explaining individual predictions.

Domain grouping
---------------
Features are grouped by their name prefix into interpretable domains:
  ZDemograph_* → Demographic (Z-scored numeric)
  ZIndividual_* → Individual
  ZFamily_*     → Family
  ZPeer_*       → Peer
  ZSchool_* / Zschool_* → School
  ZNeighbor_*   → Neighborhood
  ZCultural_*   → Cultural
  ZStr_*        → Structural / State
  Demograph_*   → Demographic (binary indicator)
  other         → Other

Usage
-----
    from analysis.gnn_explainer import gcn_feature_importance, \
        tgcn_feature_importance, domain_importance

    imp = gcn_feature_importance(model, X_all, adj_sparse, test_idx,
                                 feat_names, device)
    # imp : {feat_name: float}

    domain_imp = domain_importance(imp)
    # domain_imp : {domain: mean_importance}
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Union

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Domain mapping
# ---------------------------------------------------------------------------

_DOMAIN_RULES = [
    ("ZDemograph",  "Demographic (Z)"),
    ("ZIndividual", "Individual"),
    ("ZFamily",     "Family"),
    ("ZPeer",       "Peer"),
    ("ZSchool",     "School"),
    ("Zschool",     "School"),
    ("ZNeighbor",   "Neighborhood"),
    ("ZCultural",   "Cultural"),
    ("ZStr",        "Structural"),
    ("ZState",      "Structural"),
    ("Demograph",   "Demographic (binary)"),
]


def feature_domain(feat_name: str) -> str:
    """Return the domain label for a feature column name."""
    for prefix, label in _DOMAIN_RULES:
        if feat_name.startswith(prefix):
            return label
    return "Other"


def domain_importance(
    imp: Dict[str, float],
) -> Dict[str, float]:
    """
    Aggregate feature-level importance into domain-level summaries.

    Parameters
    ----------
    imp : {feat_name: importance_value}

    Returns
    -------
    {domain_label: mean_importance_across_features_in_domain}
    """
    domain_vals: Dict[str, List[float]] = {}
    for feat, val in imp.items():
        d = feature_domain(feat)
        domain_vals.setdefault(d, []).append(val)
    return {d: float(np.mean(vals)) for d, vals in sorted(domain_vals.items())}


# ---------------------------------------------------------------------------
# Helper: sparse adj → torch sparse tensor
# ---------------------------------------------------------------------------

def _to_torch_sparse(adj, device: str) -> torch.Tensor:
    """Convert scipy sparse OR already-torch sparse tensor to device."""
    if isinstance(adj, torch.Tensor):
        return adj.to(device)
    coo     = adj.tocoo()
    indices = torch.LongTensor(np.vstack([coo.row, coo.col])).to(device)
    values  = torch.FloatTensor(coo.data).to(device)
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()


# ---------------------------------------------------------------------------
# GCN feature importance (Task 1 — cross-sectional)
# ---------------------------------------------------------------------------

def gcn_feature_importance(
    model:      nn.Module,
    X_all:      np.ndarray,          # (N, F)
    adj_sparse: sp.csr_matrix,       # (N, N)
    test_idx:   np.ndarray,          # indices of test nodes
    feat_names: List[str],
    device:     str = "cpu",
) -> Dict[str, float]:
    """
    Gradient × input saliency averaged over test nodes.

    Returns {feat_name: mean_importance} sorted descending.
    """
    model.eval()
    adj = _to_torch_sparse(adj_sparse, device)

    X_t = torch.FloatTensor(X_all).to(device)
    X_t.requires_grad_(True)

    try:
        logits = model(X_t, adj)          # (N,)
        score  = logits[test_idx].sum()
        score.backward()

        grad = X_t.grad[test_idx].abs()   # (|test|, F)
        inp  = X_t.detach()[test_idx].abs()
        imp  = (grad * inp).mean(0).cpu().numpy()   # (F,)
    except Exception as e:
        warnings.warn(f"[GCN explainer] gradient computation failed: {e}")
        imp = np.zeros(len(feat_names))

    result = {feat_names[i]: float(imp[i]) for i in range(len(feat_names))}
    return dict(sorted(result.items(), key=lambda x: -x[1]))


# ---------------------------------------------------------------------------
# T-GCN feature importance (Task 2 — longitudinal)
# ---------------------------------------------------------------------------

def tgcn_feature_importance(
    model:     nn.Module,
    X_all:     np.ndarray,                          # (N, T, F)
    adjs:      Union[sp.csr_matrix,
                     List[sp.csr_matrix]],           # single or list[T]
    test_idx:  np.ndarray,
    feat_names: List[str],
    device:    str = "cpu",
) -> Dict[str, float]:
    """
    Gradient × input saliency for T-GCN, averaged over test nodes AND timesteps.

    The importance of feature f is:
        importance[f] = mean_{n ∈ test, t} |∂logit_n/∂X[n,t,f]| × |X[n,t,f]|

    This reflects the average influence of feature f across the full
    longitudinal history, aggregated over the population.

    Returns {feat_name: mean_importance} sorted descending.
    """
    model.eval()

    # Convert adjacency to torch
    if isinstance(adjs, list):
        adj_torch = [_to_torch_sparse(a, device) for a in adjs]
    else:
        adj_torch = _to_torch_sparse(adjs, device)

    X_t = torch.FloatTensor(X_all).to(device)
    X_t.requires_grad_(True)

    try:
        logits = model(X_t, adj_torch)     # (N,)
        score  = logits[test_idx].sum()
        score.backward()

        grad = X_t.grad[test_idx].abs()    # (|test|, T, F)
        inp  = X_t.detach()[test_idx].abs()
        # Average over test nodes AND timesteps
        imp  = (grad * inp).mean(0).mean(0).cpu().numpy()  # (F,)
    except Exception as e:
        warnings.warn(f"[T-GCN explainer] gradient computation failed: {e}")
        imp = np.zeros(len(feat_names))

    result = {feat_names[i]: float(imp[i]) for i in range(len(feat_names))}
    return dict(sorted(result.items(), key=lambda x: -x[1]))


# ---------------------------------------------------------------------------
# Summarize top-k features
# ---------------------------------------------------------------------------

def top_k_features(imp: Dict[str, float], k: int = 15) -> List[dict]:
    """Return the top-k features as a list of {rank, feature, domain, importance}."""
    sorted_feats = sorted(imp.items(), key=lambda x: -x[1])[:k]
    return [
        {
            "rank":       i + 1,
            "feature":    feat,
            "domain":     feature_domain(feat),
            "importance": round(val, 6),
        }
        for i, (feat, val) in enumerate(sorted_feats)
    ]
