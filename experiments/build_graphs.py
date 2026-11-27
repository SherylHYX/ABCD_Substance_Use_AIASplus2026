"""
Build, save, and load peer-influence graphs for the ABCD dataset.

17 graph variants:
  ID-based        (7): school | site | fam | school_site | school_fam | site_fam |
                       school_site_fam
  directed k-NN   (3): k = 5, 10, 20   (row i keeps its k nearest)
  symmetric k-NN  (3): k = 5, 10, 20   (if i chooses j, add both directions)
  Cosine          (4): density = 0.005, 0.01, 0.05, 0.1

Time-series graphs (Task 2)
---------------------------
For each variant, T adjacency matrices are built — one per observed wave.
  - kNN / cosine : rebuilt from raw features at each wave (X_raw_graph_con[:, t, :])
  - ID-based     : rebuilt from the IDs recorded at each wave (school_id,
                   site_id, family_id at session t+1).  Individuals may change
                   schools or sites across waves, so the graph is NOT assumed
                   to be static.  If no ID data exists for a given wave, a
                   self-loop-only matrix is used as a fallback.

Saved as:
  adj_{name}.npz          — single static graph (baseline t=0; Task 1)
  adj_{name}_t{t}.npz     — time-specific graph for wave t  (0-indexed)

Self-loops and row-normalization
---------------------------------
Every builder calls ``_add_selfloop_row_normalize`` (from abcd_loader), which
adds I before row-normalising: A_norm = D̃⁻¹ (A + I).  This matches the
adjacency convention expected by GCNLayer (see ``models/gnn.py``).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.abcd_loader import ABCDRealDataset, _add_selfloop_row_normalize

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_VIZ_NODES = 300
RNG_VIZ       = np.random.RandomState(42)


KNN_KS        = [5, 10, 20]
COS_DENSITIES = [0.005, 0.01, 0.05, 0.1]
ID_COMBOS = [
    "school", "site", "fam",
    "school_site", "school_fam", "site_fam",
    "school_site_fam",
]
GRAPH_NAMES   = (
    [f"knn_k{k}" for k in KNN_KS]
    + [f"knn_sym_k{k}" for k in KNN_KS]
    + [f"cos_d{d}".replace("0.", "") for d in COS_DENSITIES]
    + ID_COMBOS
)
BASE_ID_NAMES = ("school", "site", "fam")


def _id_parts_from_name(graph_name: str) -> List[str]:
    return [p for p in BASE_ID_NAMES if p in graph_name.split("_")]


def _validate_graph_names(graph_names: Optional[Sequence[str]]) -> List[str]:
    if not graph_names:
        return list(GRAPH_NAMES)

    valid = set(GRAPH_NAMES)
    selected: List[str] = []
    seen = set()
    unknown = []
    for name in graph_names:
        if name not in valid:
            unknown.append(name)
            continue
        if name not in seen:
            selected.append(name)
            seen.add(name)
    if unknown:
        raise ValueError(
            "Unknown graph name(s): "
            + ", ".join(sorted(set(unknown)))
            + f". Valid names: {', '.join(GRAPH_NAMES)}"
        )
    return selected


def _selected_and_required_graph_names(
    graph_names: Optional[Sequence[str]],
) -> tuple[List[str], List[str]]:
    selected = _validate_graph_names(graph_names)
    required = set(selected)
    for name in selected:
        if name in ID_COMBOS:
            required.update(_id_parts_from_name(name))
    ordered_required = [name for name in GRAPH_NAMES if name in required]
    return selected, ordered_required


def _filter_graph_dict(
    graphs: Dict[str, sp.csr_matrix],
    graph_names: Sequence[str],
) -> Dict[str, sp.csr_matrix]:
    return {name: graphs[name] for name in graph_names if name in graphs}


def _filter_time_graph_dict(
    time_graphs: Dict[str, List[sp.csr_matrix]],
    graph_names: Sequence[str],
) -> Dict[str, List[sp.csr_matrix]]:
    return {name: time_graphs[name] for name in graph_names if name in time_graphs}


def copy_id_graphs_from(
    source_dir: str,
    output_dir: str,
    T: Optional[int] = None,
    overwrite: bool = True,
    graph_names: Optional[Sequence[str]] = None,
) -> int:
    """Copy ID-based static and time-series graph files into output_dir."""
    if not source_dir:
        return 0

    copied = 0
    missing: List[str] = []
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "time_series"), exist_ok=True)
    _, required_names = _selected_and_required_graph_names(graph_names)
    id_names = [name for name in ID_COMBOS if name in required_names]

    for combo in id_names:
        src = os.path.join(source_dir, f"adj_{combo}.npz")
        dst = os.path.join(output_dir, f"adj_{combo}.npz")
        if os.path.exists(src):
            if overwrite or not os.path.exists(dst):
                shutil.copy2(src, dst)
                copied += 1
        else:
            missing.append(src)

        if T is None:
            t_values = []
            src_ts = os.path.join(source_dir, "time_series")
            if os.path.isdir(src_ts):
                prefix = f"adj_{combo}_t"
                suffix = ".npz"
                for fname in os.listdir(src_ts):
                    if fname.startswith(prefix) and fname.endswith(suffix):
                        t_text = fname[len(prefix):-len(suffix)]
                        if t_text.isdigit():
                            t_values.append(int(t_text))
            t_values = sorted(t_values)
        else:
            t_values = list(range(T))

        for t in t_values:
            src = os.path.join(source_dir, "time_series", f"adj_{combo}_t{t}.npz")
            dst = os.path.join(output_dir, "time_series", f"adj_{combo}_t{t}.npz")
            if os.path.exists(src):
                if overwrite or not os.path.exists(dst):
                    shutil.copy2(src, dst)
                    copied += 1
            else:
                missing.append(src)

    if copied:
        print(f"  Copied {copied} ID graph file(s) from {source_dir} -> {output_dir}")
    if missing:
        warnings.warn(
            f"ID graph copy source missing {len(missing)} file(s); "
            "missing files will be built if needed."
        )
    return copied


def remove_family_graphs(output_dir: str) -> int:
    """Remove graph files for variants that include family IDs."""
    root = Path(output_dir)
    removed = 0
    for combo in [g for g in ID_COMBOS if "fam" in g.split("_")]:
        for path in root.glob(f"adj_{combo}.npz"):
            path.unlink()
            removed += 1
        ts_root = root / "time_series"
        if ts_root.exists():
            for path in ts_root.glob(f"adj_{combo}_t*.npz"):
                path.unlink()
                removed += 1
    for name in ("graph_stats_summary.txt", "graph_time_stats.docx"):
        path = root / name
        if path.exists():
            path.unlink()
            removed += 1
    if removed:
        print(f"  Removed {removed} family-ID graph/stat file(s) from {output_dir}")
    return removed


def _id_combo_parts(combo: str) -> List[str]:
    return _id_parts_from_name(combo)


def _union_id_adjs(adjs: List[sp.csr_matrix]) -> sp.csr_matrix:
    """Union normalized ID adjacency matrices, then add self-loops and renormalize."""
    if not adjs:
        raise ValueError("At least one adjacency matrix is required")

    shape = adjs[0].shape
    W = sp.csr_matrix(shape, dtype=np.float32)
    for adj in adjs:
        A = (adj > 0).astype(np.float32).tocsr()
        A.setdiag(0)
        A.eliminate_zeros()
        W = W + A
    W = (W > 0).astype(np.float32).tocsr()
    W.setdiag(0)
    W.eliminate_zeros()
    return _add_selfloop_row_normalize(W)


# ---------------------------------------------------------------------------
# Graph statistics
# ---------------------------------------------------------------------------

def graph_statistics(adj: sp.csr_matrix, name: str) -> Dict[str, Any]:
    A   = (adj > 0).astype(np.float32).tocsr()
    N   = A.shape[0]
    degrees   = np.array(A.sum(axis=1)).flatten().astype(int)
    n_edges   = int(A.nnz) // 2
    density   = 2.0 * n_edges / max(N * (N - 1), 1)
    n_comp, labels    = csgraph.connected_components(A, directed=False)
    comp_sizes        = np.bincount(labels)
    comp_sorted       = np.sort(comp_sizes)[::-1]
    largest_cc  = int(comp_sorted[0])
    second_cc   = int(comp_sorted[1]) if len(comp_sorted) > 1 else 0
    mean_deg    = float(degrees.mean())

    def _exact_cc(A_sub):
        d   = np.array(A_sub.sum(axis=1)).flatten().astype(int)
        A2  = A_sub @ A_sub
        tri = np.array(A2.multiply(A_sub).sum(axis=1)).flatten()
        denom = (d * (d - 1)).astype(float); denom[denom == 0] = 1.0
        return float((tri / denom).mean())

    if mean_deg <= 100:
        mean_cc = _exact_cc(A); cc_note = "exact"
    else:
        rng    = np.random.RandomState(42)
        sample = rng.choice(N, size=min(500, N), replace=False)
        sub    = A[np.ix_(sample, sample)].tocsr()
        mean_cc = _exact_cc(sub) if sub.nnz > 0 else 0.0
        cc_note = f"approx (sample n={len(sample)})"

    return {
        "name": name, "n_nodes": int(N), "n_edges": int(n_edges),
        "density": round(density, 7), "mean_degree": round(mean_deg, 2),
        "median_degree": round(float(np.median(degrees)), 1),
        "min_degree": int(degrees.min()), "max_degree": int(degrees.max()),
        "std_degree": round(float(degrees.std()), 2),
        "n_isolated_nodes": int((degrees == 0).sum()),
        "n_connected_components": int(n_comp),
        "largest_component_size": largest_cc,
        "second_largest_component": second_cc,
        "mean_clustering_coeff": round(mean_cc, 4),
        "clustering_note": cc_note,
    }


def write_stats_summary(all_stats, output_dir, filename="graph_stats_summary.txt"):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    cols = [
        ("Graph",        "name",                     "<25"),
        ("N_nodes",      "n_nodes",                  ">8"),
        ("N_edges",      "n_edges",                  ">9"),
        ("Density",      "density",                  ">10"),
        ("Mean_deg",     "mean_degree",               ">9"),
        ("Med_deg",      "median_degree",             ">8"),
        ("Min_deg",      "min_degree",                ">7"),
        ("Max_deg",      "max_degree",                ">7"),
        ("Std_deg",      "std_degree",                ">7"),
        ("Isolated",     "n_isolated_nodes",          ">8"),
        ("N_CC",         "n_connected_components",    ">5"),
        ("Largest_CC",   "largest_component_size",    ">10"),
        ("2nd_CC",       "second_largest_component",  ">6"),
        ("Clust_coeff",  "mean_clustering_coeff",     ">11"),
    ]
    header  = "  ".join(f"{h:{fmt}}" for h, _, fmt in cols)
    divider = "  ".join("-" * max(len(h), int(fmt.strip("<>="))) for h, _, fmt in cols)
    lines   = ["GRAPH STATISTICS SUMMARY", "=" * len(divider), "", header, divider]
    for s in all_stats:
        row_vals = []
        for h, key, fmt in cols:
            v = s[key]
            if isinstance(v, float):
                cell = f"{v:.4f}" if "density" in key or "coeff" in key else f"{v:.2f}"
            else:
                cell = str(v)
            row_vals.append(f"{cell:{fmt}}")
        lines.append("  ".join(row_vals))
    lines += ["", "Clustering notes:"]
    for s in all_stats:
        lines.append(f"  {s['name']:<25s} {s['clustering_note']}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Graph stats → {path}")
    return path


def write_time_stats_docx(
    time_graphs:  Dict[str, List[sp.csr_matrix]],
    output_dir:   str,
    filename:     str = "graph_time_stats.docx",
) -> Optional[str]:
    """
    Write a Word document (.docx) with per-wave and time-averaged graph statistics
    for every time-series graph variant.

    Tables produced
    ---------------
    For each graph variant:
      - A per-wave row table: wave × {N_edges, density, mean_deg, n_isolated, n_CC,
        largest_CC, clustering_coeff}
      - A summary row: mean ± std across waves for each statistic
    """
    try:
        from docx import Document
        from docx.shared import Pt, Inches, RGBColor
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml.ns import qn
        from docx.oxml import OxmlElement
    except ImportError:
        warnings.warn("python-docx not installed; skipping graph stats docx.")
        return None

    def _sp(p, before=0, after=4):
        pPr = p._p.get_or_add_pPr()
        s = OxmlElement('w:spacing')
        s.set(qn('w:before'), str(before)); s.set(qn('w:after'), str(after))
        pPr.append(s)

    def _cell(table, ri, ci, text, bold=False, grey=False, size=9):
        cell = table.rows[ri].cells[ci]
        cell.text = ''
        p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(text))
        r.font.name = 'Calibri'; r.font.size = Pt(size); r.bold = bold
        if grey:
            shd = OxmlElement('w:shd')
            shd.set(qn('w:fill'), 'D9D9D9')
            shd.set(qn('w:color'), 'auto')
            shd.set(qn('w:val'), 'clear')
            cell._tc.get_or_add_tcPr().append(shd)

    STAT_COLS = [
        ("Wave",      None),
        ("N_edges",   "n_edges"),
        ("Density",   "density"),
        ("Mean_deg",  "mean_degree"),
        ("Isolated",  "n_isolated_nodes"),
        ("N_CC",      "n_connected_components"),
        ("Largest_CC","largest_component_size"),
        ("Clust",     "mean_clustering_coeff"),
    ]

    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = Inches(0.75); sec.right_margin = Inches(0.75)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("ABCD Study — Peer-Influence Graph Statistics Across Waves")
    r.bold = True; r.font.name = 'Calibri'; r.font.size = Pt(14)
    _sp(p, before=0, after=16)

    intro = doc.add_paragraph()
    intro.add_run(
        "One table per graph variant. Each row is a wave (t=0 … T-1). "
        "The final row (bold) shows the mean ± std across all waves. "
        "ID-based graphs are built from wave-specific IDs (school, site, family). "
        "kNN / cosine graphs are built from that wave's raw feature vectors."
    ).font.size = Pt(10)
    _sp(intro, after=12)

    for gname, adjs in time_graphs.items():
        T = len(adjs)
        if T == 0:
            continue

        # Per-wave statistics
        wave_stats: List[Dict] = []
        for t, adj in enumerate(adjs):
            try:
                s = graph_statistics(adj, f"{gname}_t{t}")
            except Exception as e:
                warnings.warn(f"graph_statistics failed for {gname} t={t}: {e}")
                continue
            s["_wave"] = t
            wave_stats.append(s)

        if not wave_stats:
            continue

        # Heading
        hp = doc.add_paragraph()
        hr = hp.add_run(f"Variant: {gname}  (T = {T} waves)")
        hr.bold = True; hr.font.name = 'Calibri'; hr.font.size = Pt(11)
        _sp(hp, before=10, after=4)

        # Table: (T + 2) rows × len(STAT_COLS) cols  (+1 header, +1 mean±std)
        n_rows = 1 + len(wave_stats) + 1
        n_cols = len(STAT_COLS)
        table = doc.add_table(rows=n_rows, cols=n_cols)
        table.style = 'Table Grid'

        # Header row
        for ci, (hdr, _) in enumerate(STAT_COLS):
            _cell(table, 0, ci, hdr, bold=True, grey=True, size=8)

        # Per-wave rows
        for ri, s in enumerate(wave_stats, 1):
            _cell(table, ri, 0, f"t={s['_wave']}", size=8)
            for ci, (hdr, key) in enumerate(STAT_COLS[1:], 1):
                v = s.get(key, "")
                txt = (f"{v:.4f}" if isinstance(v, float) and ("density" in key or "coeff" in key)
                       else f"{v:.2f}" if isinstance(v, float)
                       else str(v))
                _cell(table, ri, ci, txt, size=8)

        # Mean ± std row
        mr = 1 + len(wave_stats)
        _cell(table, mr, 0, "mean±std", bold=True, grey=True, size=8)
        for ci, (hdr, key) in enumerate(STAT_COLS[1:], 1):
            vals = [s[key] for s in wave_stats if key in s and isinstance(s[key], (int, float))]
            if vals:
                txt = f"{np.mean(vals):.3f}±{np.std(vals):.3f}"
            else:
                txt = "N/A"
            _cell(table, mr, ci, txt, bold=True, grey=True, size=8)

        # Caption
        cap = doc.add_paragraph()
        cap.add_run(
            f"Table: {gname} — statistics per wave (N={wave_stats[0].get('n_nodes', '?')} nodes)."
        ).font.size = Pt(9)
        cap.runs[0].italic = True
        _sp(cap, before=2, after=10)

    os.makedirs(output_dir, exist_ok=True)
    docx_path = os.path.join(output_dir, filename)
    doc.save(docx_path)
    print(f"  Graph time-stats docx → {docx_path}")
    return docx_path


# ---------------------------------------------------------------------------
# Build all static graphs (one per variant, from baseline t=0 features)
# ---------------------------------------------------------------------------

def _graph_feature_block(dataset: ABCDRealDataset, z_only: bool) -> np.ndarray:
    """Return raw graph-construction features, optionally dropping demographics."""
    X = dataset._X_raw_graph_con
    if not z_only:
        return X

    if hasattr(dataset, "demo_feature_mask_graph_con"):
        z_mask = ~dataset.demo_feature_mask_graph_con
        return X[:, :, z_mask]

    # Older preprocessing caches did not persist graph-construction masks.
    # Graph features are ordered as Z columns followed by demographic columns.
    n_z = int((~dataset.demo_feature_mask).sum())
    return X[:, :, :n_z]


def build_all_graphs(
    dataset: ABCDRealDataset,
    cfg: dict,
    z_only: bool = False,
    graph_names: Optional[Sequence[str]] = None,
) -> Dict[str, sp.csr_matrix]:
    """
    Build static peer-influence graphs from baseline (t=0) features.
    Self-loops + row-normalization are applied inside each builder.
    """
    selected_names, required_names = _selected_and_required_graph_names(graph_names)
    selected_set = set(selected_names)
    required_set = set(required_names)
    graphs: Dict[str, sp.csr_matrix] = {}

    X_graph_raw = _graph_feature_block(dataset, z_only)
    X_base_raw = X_graph_raw[:, 0, :]   # (N, F) raw, NaN preserved

    for k in KNN_KS:
        name = f"knn_k{k}"
        if name not in selected_set:
            continue
        print(f"  Building directed kNN graph: k={k} …", end=" ", flush=True)
        adj = ABCDRealDataset._build_knn_adj(X_base_raw, k)
        graphs[name] = adj
        print(f"edges={adj.nnz}  mean_deg={adj.nnz/len(dataset):.1f}")

    for k in KNN_KS:
        name = f"knn_sym_k{k}"
        if name not in selected_set:
            continue
        print(f"  Building symmetric kNN graph: k={k} …", end=" ", flush=True)
        adj = ABCDRealDataset._build_knn_sym_adj(X_base_raw, k)
        graphs[name] = adj
        print(f"edges={adj.nnz}  mean_deg={adj.nnz/len(dataset):.1f}")

    for density in COS_DENSITIES:
        name = f"cos_d{density}".replace("0.", "")
        if name not in selected_set:
            continue
        print(f"  Building cosine graph: density={density} …", end=" ", flush=True)
        adj = ABCDRealDataset._build_cosine_adj(X_base_raw, density)
        graphs[name] = adj
        print(f"edges={adj.nnz}  mean_deg={adj.nnz/len(dataset):.1f}")

    for combo in ("school", "site", "fam"):
        if combo not in required_set:
            continue
        print(f"  Building ID graph: {combo} …", end=" ", flush=True)
        try:
            # Use wave=1 (baseline) so static graphs are identical to time-series t=0;
            # this lets Task 1 reuse time-series t=0 files without recomputation.
            adj = dataset._build_id_combo_adj([combo], wave=1)
            graphs[combo] = adj
            print(f"edges={adj.nnz}  mean_deg={adj.nnz/len(dataset):.1f}")
        except Exception as e:
            warnings.warn(f"Failed to build {combo}: {e}")

    for combo in ("school_site", "school_fam", "site_fam", "school_site_fam"):
        if combo not in selected_set:
            continue
        print(f"  Combining ID graph: {combo} …", end=" ", flush=True)
        try:
            parts = _id_combo_parts(combo)
            adj = _union_id_adjs([graphs[p] for p in parts])
            graphs[combo] = adj
            print(f"edges={adj.nnz}  mean_deg={adj.nnz/len(dataset):.1f}")
        except Exception as e:
            warnings.warn(f"Failed to combine {combo}: {e}")

    return _filter_graph_dict(graphs, selected_names)


# ---------------------------------------------------------------------------
# Build time-series graphs (one graph per wave per variant)
# ---------------------------------------------------------------------------

def build_time_graphs(
    dataset: ABCDRealDataset,
    graph_dir: str,
    z_only: bool = False,
    graph_names: Optional[Sequence[str]] = None,
) -> Dict[str, List[sp.csr_matrix]]:
    """
    Build one graph per timestep per variant.

    Returns
    -------
    time_graphs : {name: [adj_t0, adj_t1, ..., adj_{T-1}]}
        ID-based graphs are rebuilt from wave-selected, forward-filled IDs.
        kNN / cosine graphs are rebuilt from raw features at each t.

    Also saves  adj_{name}_t{t}.npz  files.  Skips variants whose files
    already exist to allow resume.
    """
    os.makedirs(graph_dir, exist_ok=True)
    T = dataset.n_timesteps
    selected_names, required_names = _selected_and_required_graph_names(graph_names)
    selected_set = set(selected_names)
    required_set = set(required_names)
    time_graphs: Dict[str, List[sp.csr_matrix]] = {}
    X_graph_raw = _graph_feature_block(dataset, z_only)

    # ── kNN graphs per wave ───────────────────────────────────────────────
    print(f"  Building time-series directed kNN graphs …")
    for k in KNN_KS:
        name = f"knn_k{k}"
        if name not in selected_set:
            continue
        adjs = []
        all_exist = all(
            os.path.exists(os.path.join(graph_dir, f"adj_{name}_t{t}.npz"))
            for t in range(T)
        )
        if all_exist:
            print(f"    [skip] {name}")
            for t in range(T):
                adjs.append(sp.load_npz(os.path.join(graph_dir, f"adj_{name}_t{t}.npz")))
            time_graphs[name] = adjs
            continue

        for t in range(T):
            X_t = X_graph_raw[:, t, :]   # (N, F), NaN for missing individuals
            adj = ABCDRealDataset._build_knn_adj(X_t, k)
            sp.save_npz(os.path.join(graph_dir, f"adj_{name}_t{t}.npz"), adj)
            adjs.append(adj)
        print(f"    {name}: T={T} built")
        time_graphs[name] = adjs

    print(f"  Building time-series symmetric kNN graphs …")
    for k in KNN_KS:
        name = f"knn_sym_k{k}"
        if name not in selected_set:
            continue
        adjs = []
        all_exist = all(
            os.path.exists(os.path.join(graph_dir, f"adj_{name}_t{t}.npz"))
            for t in range(T)
        )
        if all_exist:
            print(f"    [skip] {name}")
            for t in range(T):
                adjs.append(sp.load_npz(os.path.join(graph_dir, f"adj_{name}_t{t}.npz")))
            time_graphs[name] = adjs
            continue

        for t in range(T):
            X_t = X_graph_raw[:, t, :]
            adj = ABCDRealDataset._build_knn_sym_adj(X_t, k)
            sp.save_npz(os.path.join(graph_dir, f"adj_{name}_t{t}.npz"), adj)
            adjs.append(adj)
        print(f"    {name}: T={T} built")
        time_graphs[name] = adjs

    # ── Cosine graphs per wave ────────────────────────────────────────────
    print(f"  Building time-series cosine graphs …")
    for density in COS_DENSITIES:
        name = f"cos_d{density}".replace("0.", "")
        if name not in selected_set:
            continue
        adjs = []
        all_exist = all(
            os.path.exists(os.path.join(graph_dir, f"adj_{name}_t{t}.npz"))
            for t in range(T)
        )
        if all_exist:
            print(f"    [skip] {name}")
            for t in range(T):
                adjs.append(sp.load_npz(os.path.join(graph_dir, f"adj_{name}_t{t}.npz")))
            time_graphs[name] = adjs
            continue

        for t in range(T):
            X_t = X_graph_raw[:, t, :]
            adj = ABCDRealDataset._build_cosine_adj(X_t, density)
            sp.save_npz(os.path.join(graph_dir, f"adj_{name}_t{t}.npz"), adj)
            adjs.append(adj)
        print(f"    {name}: T={T} built")
        time_graphs[name] = adjs

    # ── ID-based graphs ──────────────────────────────────────────────────
    # Build school/site/fam directly from IDs, then derive combo graphs as
    # unions of those base adjacency matrices at each wave.
    print(f"  Building time-series ID graphs (base + union combos, T={T}) …")
    for combo in ("school", "site", "fam"):
        if combo not in required_set:
            continue
        adjs = []
        all_exist = all(
            os.path.exists(os.path.join(graph_dir, f"adj_{combo}_t{t}.npz"))
            for t in range(T)
        )
        if all_exist:
            print(f"    [skip] {combo} (all T files exist)")
            for t in range(T):
                adjs.append(sp.load_npz(os.path.join(graph_dir, f"adj_{combo}_t{t}.npz")))
            time_graphs[combo] = adjs
            continue

        for t in range(T):
            wave = t + 1   # session_id is 1-indexed
            try:
                adj_t = dataset._build_id_combo_adj([combo], wave=wave)
            except Exception as e:
                warnings.warn(f"Failed to build {combo} at wave {wave}: {e}")
                N = len(dataset)
                adj_t = _add_selfloop_row_normalize(
                    sp.csr_matrix((N, N), dtype=np.float32)
                )
            sp.save_npz(os.path.join(graph_dir, f"adj_{combo}_t{t}.npz"), adj_t)
            adjs.append(adj_t)
        print(f"    {combo}: built T={len(adjs)}  (edges at t=0: {adjs[0].nnz if adjs else 0})")
        time_graphs[combo] = adjs

    for combo in ("school_site", "school_fam", "site_fam", "school_site_fam"):
        if combo not in selected_set:
            continue
        adjs = []
        all_exist = all(
            os.path.exists(os.path.join(graph_dir, f"adj_{combo}_t{t}.npz"))
            for t in range(T)
        )
        if all_exist:
            print(f"    [skip] {combo} (all T files exist)")
            for t in range(T):
                adjs.append(sp.load_npz(os.path.join(graph_dir, f"adj_{combo}_t{t}.npz")))
            time_graphs[combo] = adjs
            continue

        parts = _id_combo_parts(combo)
        for t in range(T):
            try:
                adj_t = _union_id_adjs([time_graphs[p][t] for p in parts])
            except Exception as e:
                warnings.warn(f"Failed to combine {combo} at t={t}: {e}")
                N = len(dataset)
                adj_t = _add_selfloop_row_normalize(
                    sp.csr_matrix((N, N), dtype=np.float32)
                )
            sp.save_npz(os.path.join(graph_dir, f"adj_{combo}_t{t}.npz"), adj_t)
            adjs.append(adj_t)
        print(f"    {combo}: combined T={len(adjs)}  (edges at t=0: {adjs[0].nnz if adjs else 0})")
        time_graphs[combo] = adjs


    return _filter_time_graph_dict(time_graphs, selected_names)


# ---------------------------------------------------------------------------
# Save / load static graphs
# ---------------------------------------------------------------------------

def save_graphs(graphs: Dict[str, sp.csr_matrix], output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    for name, adj in graphs.items():
        path = os.path.join(output_dir, f"adj_{name}.npz")
        sp.save_npz(path, adj.tocsr())
        print(f"  Saved {path}  ({adj.nnz} edges)")


def load_graphs(graph_dir: str) -> Dict[str, sp.csr_matrix]:
    """Load static adj_{name}.npz files (not time-series files)."""
    graphs = {}
    for fname in sorted(os.listdir(graph_dir)):
        if fname.startswith("adj_") and fname.endswith(".npz"):
            # Skip time-series files (adj_{name}_t{t}.npz)
            stem = fname[4:-4]   # strip "adj_" and ".npz"
            parts = stem.rsplit("_t", 1)
            if len(parts) == 2 and parts[1].isdigit():
                continue   # time-series file
            graphs[stem] = sp.load_npz(os.path.join(graph_dir, fname))
    print(f"[load_graphs] Loaded {len(graphs)} static adjacency matrices from {graph_dir}")
    return graphs


def load_time_graphs(
    graph_dir: str,
    T: int,
    graph_names: Optional[Sequence[str]] = None,
) -> Dict[str, List[sp.csr_matrix]]:
    """
    Load time-series adjacency files.

    Returns {name: [adj_t0, ..., adj_{T-1}]} for each variant whose
    full set of T files exists.
    """
    selected_names = _validate_graph_names(graph_names)
    time_graphs: Dict[str, List[sp.csr_matrix]] = {}
    for gname in selected_names:
        files = [os.path.join(graph_dir, f"adj_{gname}_t{t}.npz") for t in range(T)]
        if all(os.path.exists(p) for p in files):
            time_graphs[gname] = [sp.load_npz(p) for p in files]
        else:
            missing = sum(1 for p in files if not os.path.exists(p))
            warnings.warn(f"[load_time_graphs] {gname}: {missing}/{T} files missing – skipping")
    print(f"[load_time_graphs] Loaded {len(time_graphs)}/{len(selected_names)} time-series graphs (T={T})")
    return time_graphs


# ---------------------------------------------------------------------------
# Visualize with NetworkX (unchanged from previous version)
# ---------------------------------------------------------------------------

def visualize_graph(adj, name, output_dir, n_sample=MAX_VIZ_NODES, seed=42):
    try:
        import networkx as nx
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
    except ImportError:
        warnings.warn("networkx or matplotlib not installed – skipping plot.")
        return

    N = adj.shape[0]
    rng = np.random.RandomState(seed)
    idx = np.sort(rng.choice(N, size=min(n_sample, N), replace=False))
    sub = adj[np.ix_(idx, idx)]
    coo = sub.tocoo()
    G   = nx.Graph()
    G.add_nodes_from(range(len(idx)))
    for r, c, w in zip(coo.row, coo.col, coo.data):
        if r < c:
            G.add_edge(int(r), int(c), weight=float(w))

    deg      = np.array([d for _, d in G.degree()])
    deg_norm = (deg - deg.min()) / max(deg.max() - deg.min(), 1e-9)
    node_colors  = [cm.viridis(v) for v in deg_norm]
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
    max_w        = max(edge_weights) if edge_weights else 1.0
    edge_widths  = [0.3 + 1.5 * w / max_w for w in edge_weights]

    fig, ax = plt.subplots(figsize=(8, 8))
    pos = nx.spring_layout(G, seed=seed, k=1.5 / max(len(G), 1) ** 0.5)
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=30, ax=ax)
    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.4, ax=ax)
    ax.set_title(f"Graph: {name}  (N={N}, showing {len(idx)} nodes)", fontsize=11)
    ax.axis("off")
    sm = plt.cm.ScalarMappable(cmap="viridis",
                               norm=plt.Normalize(vmin=deg.min(), vmax=deg.max()))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Degree", shrink=0.7)
    os.makedirs(output_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(output_dir, f"graph_{name}.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved graph_{name}.{{png,pdf}}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path",   required=True)
    parser.add_argument("--output-dir",  default="graphs")
    parser.add_argument("--config",      default="configs/config.yaml")
    parser.add_argument("--no-plots",    action="store_true")
    parser.add_argument("--no-time-series", action="store_true",
                        help="Skip building time-series graphs (built by default)")
    parser.add_argument("--z-only", action="store_true",
                        help="Build kNN/cosine graphs from Z features only")
    parser.add_argument("--copy-id-graphs-from", default=None,
                        help="Copy ID-based graph files from this normal graph directory before building")
    parser.add_argument("--force-fam-graphs", action="store_true",
                        help="Delete existing family-ID graph variants before building/loading graphs")
    parser.add_argument("--graph-names", nargs="+", default=None,
                        help="Optional subset of graph variants to build/load")
    args = parser.parse_args()
    selected_names = _validate_graph_names(args.graph_names)

    import yaml
    cfg = yaml.safe_load(open(args.config))
    from data.abcd_loader import ABCDDataConfig
    data_cfg = ABCDDataConfig(
        **{k: v for k, v in cfg.get("abcd_data", {}).items()
           if k in ABCDDataConfig.__dataclass_fields__}
    )
    data_cfg.graph_method = "none"

    print("\n=== Loading dataset ===")
    dataset = ABCDRealDataset(args.data_path, config=data_cfg)

    if args.force_fam_graphs:
        print(f"\n=== Removing existing family-ID graphs from {args.output_dir} ===")
        remove_family_graphs(args.output_dir)

    if args.copy_id_graphs_from:
        print(f"\n=== Copying ID graphs from {args.copy_id_graphs_from} ===")
        copy_id_graphs_from(
            args.copy_id_graphs_from,
            args.output_dir,
            dataset.n_timesteps,
            graph_names=selected_names,
        )

    # Build time-series graphs first — they serve double duty:
    # Task 2 T-GCN uses all T timesteps; Task 1 reuses t=0 as its static graph.
    tg_dir = os.path.join(args.output_dir, "time_series")
    if not args.no_time_series:
        print(f"\n=== Building time-series graphs → {tg_dir} ===")
        time_graphs = build_time_graphs(
            dataset, tg_dir, z_only=args.z_only, graph_names=selected_names
        )
    else:
        time_graphs = load_time_graphs(
            tg_dir, dataset.n_timesteps, graph_names=selected_names
        )

    # Static graphs for Task 1: load from t=0 (just built above) if available;
    # fall back to loading existing static files; only rebuild as last resort.
    _static_complete = os.path.isdir(args.output_dir) and all(
        os.path.exists(os.path.join(args.output_dir, f"adj_{gn}.npz"))
        for gn in selected_names
    )
    _t0_complete = os.path.isdir(tg_dir) and all(
        os.path.exists(os.path.join(tg_dir, f"adj_{gn}_t0.npz"))
        for gn in selected_names
    )
    if _static_complete:
        print(f"\n=== Static graphs already built — loading from {args.output_dir} ===")
        graphs = _filter_graph_dict(load_graphs(args.output_dir), selected_names)
    elif _t0_complete:
        print(f"\n=== Static graphs: loading from time-series t=0 ===")
        graphs = {
            gn: sp.load_npz(os.path.join(tg_dir, f"adj_{gn}_t0.npz"))
            for gn in selected_names
        }
        save_graphs(graphs, args.output_dir)
    else:
        print(f"\n=== Building static graphs → {args.output_dir} ===")
        graphs = build_all_graphs(
            dataset, cfg, z_only=args.z_only, graph_names=selected_names
        )
        save_graphs(graphs, args.output_dir)

    print(f"\n=== Graph statistics (static) ===")
    all_stats = []
    for name, adj in graphs.items():
        s = graph_statistics(adj, name)
        all_stats.append(s)
        print(f"  {name}: E={s['n_edges']} deg={s['mean_degree']:.1f} CC={s['mean_clustering_coeff']:.3f}")
    write_stats_summary(all_stats, args.output_dir)

    if time_graphs:
        print(f"\n=== Graph statistics (time-series) → graph_time_stats.docx ===")
        write_time_stats_docx(time_graphs, args.output_dir)

    if not args.no_plots:
        plot_dir = os.path.join(args.output_dir, "plots")
        for name, adj in graphs.items():
            visualize_graph(adj, name, plot_dir)

    print(f"\nDone. {len(graphs)} static + {len(time_graphs)} time-series graphs in {args.output_dir}/")


if __name__ == "__main__":
    main()
