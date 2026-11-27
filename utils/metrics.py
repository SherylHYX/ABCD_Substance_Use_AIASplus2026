"""Evaluation metrics for regression and classification tasks."""

from __future__ import annotations

import numpy as np
from collections import defaultdict
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    f1_score,
    classification_report,
)
from typing import Dict, List, Optional


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prefix: str = "",
) -> Dict[str, float]:
    """
    Metrics for substance-use probability prediction (continuous target).

    Parameters
    ----------
    y_true : ground-truth probabilities or stages (continuous)
    y_pred : predicted values (in [0, 1])
    """
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    metrics: Dict[str, float] = {
        "mse":  float(mean_squared_error(y_true, y_pred)),
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2":   float(r2_score(y_true, y_pred)),
    }

    # AUC requires binary-ish target; skip if all-same class
    y_bin = (y_true > 0.5).astype(int)
    if len(np.unique(y_bin)) > 1:
        metrics["auc_roc"] = float(roc_auc_score(y_bin, y_pred))
        metrics["auc_pr"]  = float(average_precision_score(y_bin, y_pred))

    if prefix:
        metrics = {f"{prefix}/{k}": v for k, v in metrics.items()}

    return metrics


def compute_classification_metrics(
    y_true:    np.ndarray,      # integer class labels
    y_pred:    np.ndarray,      # integer class labels or probabilities
    n_classes: int = 3,
    prefix:    str = "",
) -> Dict[str, float]:
    """
    Metrics for trajectory classification (3 classes).
    """
    y_true = y_true.flatten()
    if y_pred.ndim > 1:             # probabilities → argmax
        y_pred_cls = y_pred.argmax(axis=-1)
        y_prob     = y_pred
    else:
        y_pred_cls = y_pred.flatten().astype(int)
        y_prob     = None

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred_cls)),
        "f1_macro": float(f1_score(y_true, y_pred_cls, average="macro",  zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred_cls, average="weighted", zero_division=0)),
    }

    if y_prob is not None and y_prob.shape[1] == n_classes:
        try:
            metrics["auc_roc_ovr"] = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            )
        except Exception:
            pass

    if prefix:
        metrics = {f"{prefix}/{k}": v for k, v in metrics.items()}

    return metrics


# ---------------------------------------------------------------------------
# Tracker for training loops
# ---------------------------------------------------------------------------

class MetricsTracker:
    """Accumulates per-epoch metrics and computes running means."""

    def __init__(self):
        self._history: Dict[str, List[float]] = defaultdict(list)

    def update(self, metrics: Dict[str, float]):
        for k, v in metrics.items():
            self._history[k].append(float(v))

    def last(self, key: str) -> float:
        return self._history[key][-1] if self._history[key] else float("nan")

    def history(self, key: str) -> List[float]:
        return self._history[key]

    def all_keys(self) -> List[str]:
        return list(self._history.keys())

    def summary(self) -> str:
        lines = []
        for k, vs in self._history.items():
            lines.append(f"  {k}: final={vs[-1]:.4f}  best={min(vs) if 'loss' in k else max(vs):.4f}")
        return "\n".join(lines)
