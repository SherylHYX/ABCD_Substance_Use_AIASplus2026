"""
Generate a summary Word document (.docx) from experiment results.

Produces  summary_results.docx  in the output directory with:
  - One table per (task, outcome) showing all models × all metrics
  - Bold highlighting for the best value in each column
  - Feature importance tables (top 10) for each (task, outcome), averaged
    over seeds
  - Domain-level importance tables

Usage
-----
    from utils.result_docx import generate_summary_docx
    generate_summary_docx(all_results, seeds, y_vars, tasks, out_dir, docx_path)
"""

from __future__ import annotations

import os
import json
import warnings
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np

try:
    from docx import Document
    from docx.shared import Pt, Inches, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    _DOCX_AVAILABLE = True
except ImportError:
    _DOCX_AVAILABLE = False


_METRIC_KEYS = ("auc_roc", "auc_pr", "bal_acc", "f1_macro")
_METRIC_LABELS = {
    "auc_roc":  "AUC-ROC",
    "auc_pr":   "AUC-PR",
    "bal_acc":  "Bal.Acc.",
    "f1_macro": "F1-macro",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sp(p, before=0, after=4):
    pPr = p._p.get_or_add_pPr()
    s = OxmlElement('w:spacing')
    s.set(qn('w:before'), str(before)); s.set(qn('w:after'), str(after))
    pPr.append(s)


def _heading(doc, text, level=1):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold = True
    r.font.name = 'Calibri'
    r.font.size = Pt(14 if level == 1 else 11)
    _sp(p, before=12, after=6)


def _body(doc, text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(text); r.font.name = 'Calibri'; r.font.size = Pt(10)
    _sp(p)


def _set_cell(table, row_idx, col_idx, text, bold=False, size=9, grey=False):
    cell = table.rows[row_idx].cells[col_idx]
    cell.text = ''
    p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(str(text))
    r.font.name = 'Calibri'; r.font.size = Pt(size); r.bold = bold
    if grey:
        shading = OxmlElement('w:shd')
        shading.set(qn('w:fill'), 'D9D9D9')
        shading.set(qn('w:color'), 'auto')
        shading.set(qn('w:val'), 'clear')
        cell._tc.get_or_add_tcPr().append(shading)


def _caption(doc, text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(text); r.font.name = 'Calibri'; r.font.size = Pt(9); r.italic = True
    _sp(p, before=2, after=8)


# ---------------------------------------------------------------------------
# Collect means and stds from all_results
# ---------------------------------------------------------------------------

def _collect_stats(
    all_results: Dict,
    seeds: List[int],
    task_id: int,
    y_name: str,
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """
    Returns {model: {metric: (mean, std)}} averaged across seeds.

    Handles two JSON key formats:
      - prefixed:   {"ModelName/auc_roc": 0.7, ...}  (current format)
      - flat:       {"auc_roc": 0.7, ...}             (legacy format)
    """
    model_vals: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for seed in seeds:
        k = (task_id, y_name, seed)
        seed_data = all_results.get(k, {})
        if not isinstance(seed_data, dict):
            continue
        for model, res in seed_data.items():
            if not isinstance(res, dict):
                continue
            for mk in _METRIC_KEYS:
                # Try prefixed key first, then flat key
                v = res.get(f"{model}/{mk}", res.get(mk, float("nan")))
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    v = float("nan")
                if not np.isnan(v):
                    model_vals[model][mk].append(v)

    stats: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for model, mdict in model_vals.items():
        stats[model] = {}
        for mk in _METRIC_KEYS:
            vals = mdict.get(mk, [])
            if vals:
                sd = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
                stats[model][mk] = (float(np.mean(vals)), float(sd))
            else:
                stats[model][mk] = (float("nan"), float("nan"))
    return stats


def _best_per_col(stats: Dict[str, Dict[str, Tuple[float, float]]]) -> Dict[str, str]:
    """Return {metric: model_with_best_mean}."""
    best: Dict[str, Tuple[float, str]] = {}
    for model, mdict in stats.items():
        for mk, (mu, _) in mdict.items():
            if not np.isnan(mu):
                if mk not in best or mu > best[mk][0]:
                    best[mk] = (mu, model)
    return {mk: v[1] for mk, v in best.items()}


# ---------------------------------------------------------------------------
# Build results table
# ---------------------------------------------------------------------------

def _add_results_table(doc, stats: Dict, caption_text: str, table_num: int):
    """Add a model × metric table with bold best values."""
    models = sorted(stats.keys())
    metrics = list(_METRIC_KEYS)
    best_model = _best_per_col(stats)

    n_rows = 1 + len(models)
    n_cols = 1 + len(metrics)
    table = doc.add_table(rows=n_rows, cols=n_cols)
    table.style = 'Table Grid'

    # Header
    _set_cell(table, 0, 0, "Model", bold=True, grey=True)
    for ci, mk in enumerate(metrics, 1):
        _set_cell(table, 0, ci, _METRIC_LABELS[mk], bold=True, grey=True)

    # Rows
    for ri, model in enumerate(models, 1):
        _set_cell(table, ri, 0, model, size=8)
        for ci, mk in enumerate(metrics, 1):
            mu, sd = stats[model].get(mk, (float("nan"), float("nan")))
            if not np.isnan(mu):
                txt  = f"{mu:.3f}±{sd:.3f}"
                bold = (best_model.get(mk) == model)
            else:
                txt  = "N/A"
                bold = False
            _set_cell(table, ri, ci, txt, bold=bold, size=8)

    _caption(doc, f"Table {table_num}. {caption_text}")


# ---------------------------------------------------------------------------
# Feature importance table (top 10 across models)
# ---------------------------------------------------------------------------

def _add_importance_table(doc, fi_path: str, caption_text: str, table_num: int):
    """Load feature importance JSON and add a top-10 table per model."""
    if not os.path.exists(fi_path):
        _body(doc, f"[Feature importance file not found: {fi_path}]")
        return

    with open(fi_path) as f:
        fi_data = json.load(f)

    for model, info in fi_data.items():
        top15 = info.get("top_15_features", [])
        if not top15:
            continue
        domain = info.get("domain_importance", {})

        _heading(doc, f"  {model}", level=2)

        # Top-10 features table
        top10 = top15[:10]
        n_rows = 1 + len(top10)
        table = doc.add_table(rows=n_rows, cols=4)
        table.style = 'Table Grid'
        for ci, hdr in enumerate(["Rank", "Feature", "Domain", "Mean |importance|"]):
            _set_cell(table, 0, ci, hdr, bold=True, grey=True)
        for ri, entry in enumerate(top10, 1):
            _set_cell(table, ri, 0, str(entry["rank"]), size=8)
            _set_cell(table, ri, 1, entry["feature"], size=8)
            _set_cell(table, ri, 2, entry["domain"], size=8)
            _set_cell(table, ri, 3, f"{entry['importance']:.4f}", size=8)
        _caption(doc, f"Top 10 features — {model}")

        # Domain summary table
        if domain:
            _heading(doc, "  Domain summary", level=2)
            n_rows_d = 1 + len(domain)
            table_d = doc.add_table(rows=n_rows_d, cols=2)
            table_d.style = 'Table Grid'
            _set_cell(table_d, 0, 0, "Domain", bold=True, grey=True)
            _set_cell(table_d, 0, 1, "Mean importance", bold=True, grey=True)
            domain_sorted = sorted(domain.items(), key=lambda x: -x[1])
            for ri, (dom, val) in enumerate(domain_sorted, 1):
                _set_cell(table_d, ri, 0, dom, size=8)
                _set_cell(table_d, ri, 1, f"{val:.4f}", size=8)
            _caption(doc, f"Domain-level importance — {model}")


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def generate_summary_docx(
    all_results:  Dict,
    seeds:        List[int],
    y_vars:       List[str],
    tasks:        List[int],
    out_dir:      str,
    docx_path:    str,
):
    if not _DOCX_AVAILABLE:
        warnings.warn("python-docx not installed; skipping Word summary.")
        return

    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = Inches(1.0); sec.right_margin = Inches(1.0)

    # Title
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("ABCD Study — Substance Use Prediction: Results Summary")
    r.bold = True; r.font.name = 'Calibri'; r.font.size = Pt(16)
    _sp(p, before=0, after=20)

    _body(doc, "Bold values indicate the best mean metric in each column.")

    table_num = 1

    try:
        for task_id in sorted(tasks):
            task_label = "Cross-Sectional" if task_id == 1 else "Longitudinal"
            _heading(doc, f"Task {task_id}: {task_label} Prediction")

            for y_name in sorted(y_vars):
                _heading(doc, f"  Outcome: {y_name}", level=2)

                try:
                    stats = _collect_stats(all_results, seeds, task_id, y_name)
                    if stats:
                        _add_results_table(
                            doc, stats,
                            f"Task {task_id} — {y_name}: all metrics "
                            f"(mean±std, {len(seeds)} seeds). Best per column in bold.",
                            table_num,
                        )
                        table_num += 1
                    else:
                        _body(doc, "[No results found for this task/outcome combination.]")
                except Exception as e:
                    warnings.warn(f"Results table failed for task{task_id}/{y_name}: {e}")
                    _body(doc, f"[Results table error: {e}]")

                # Feature importance section
                fi_path = os.path.join(
                    out_dir, f"feature_importance_task{task_id}_{y_name}.json"
                )
                if os.path.exists(fi_path):
                    try:
                        _heading(doc,
                                 f"  Feature Importance — Task {task_id} / {y_name}",
                                 level=2)
                        _add_importance_table(
                            doc, fi_path,
                            f"Feature importance — Task {task_id} / {y_name}",
                            table_num,
                        )
                    except Exception as e:
                        warnings.warn(
                            f"Importance table failed for task{task_id}/{y_name}: {e}")
                        _body(doc, f"[Feature importance table error: {e}]")
    finally:
        # Always save — even if some sections failed — so the file is never missing.
        os.makedirs(os.path.dirname(os.path.abspath(docx_path)), exist_ok=True)
        doc.save(docx_path)
        print(f"Word summary → {docx_path}")
