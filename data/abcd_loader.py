"""
Real ABCD dataset loader for substance-use onset prediction.

Feature columns
---------------
Two groups are included:
  1. Z-features  : all columns whose name starts with ``feature_prefix`` (default "Z").
                   These are continuous standardized measures.  FIML imputation is
                   applied to missing values.
  2. Demographic : all columns starting with ``demo_prefix`` (default "Demograph_"),
                   for non-NN models EXCLUDING those in ``demo_exclude`` (default:
                   ["Demograph_NonHispanic_White"] to avoid perfect multicollinearity,
                   but not in graph construction).
                   For NN models and graph construction, not excluding any columns
                   but add columns for those in "demo_expand" (default: ["Demograph_ChildSex"]
                   to give meanings of the other class, only in graph construction).
                   No binary-value check is applied — any Demograph_ column (binary,
                   ordinal, or continuous) is included.
                   These are forward/backward filled across sessions; observed
                   later values remain in place. FIML is NOT applied.

Together these produce the feature set used in all models (F features per node).

Graph construction
------------------
17 peer-influence graph variants are supported (built externally by
``experiments/build_graphs.py``):
  - directed k-NN  (3): k ∈ {5, 10, 20}  — each row keeps its k nearest
  - symmetric k-NN (3): k ∈ {5, 10, 20}  — neighbor support is symmetrized
  - Cosine         (4): top-p fraction by masked cosine similarity
  - ID-based       (7): school | site | fam | and multi-ID combinations

ALL graph builders add self-loops (A ← A + I) BEFORE row-normalization, so
that each GCN message-passing step blends neighbor information with the node's
own features.  Row-normalization (D̃⁻¹ Ã) is applied after the self-loop addition.

kNN notes
---------
``knn_k*`` graphs are directed (row i keeps its k nearest columns; the
resulting matrix is generally asymmetric). ``knn_sym_k*`` graphs use the same
masked Euclidean search, then add the reverse edge for every selected neighbor
edge before self-loop addition and row-normalization.

Time-series graphs
------------------
For Task 2 (longitudinal), each timestep t uses the graph built from the raw
features at that wave.  The adjacency matrices are built externally and loaded
as a list [adj_t0, adj_t1, ..., adj_{T-1}]; the TemporalGCNClassifier
accepts this list and applies adj_t at wave t.

Cache
-----
Preprocessed tensors use a configuration hash in their filenames. They are
stored under ABCD_CACHE_DIR when set, otherwise next to the CSV. Source path,
size, nanosecond mtime, configuration and cache format are checked before reuse.
"""

from __future__ import annotations

import os
import hashlib
import json
import tempfile
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset

from data.fiml import FIMLImputer


# ---------------------------------------------------------------------------
# Preprocessing cache helpers
# ---------------------------------------------------------------------------

def _preprocess_cache_path(csv_path: str, config=None) -> str:
    """Return the path for the preprocessed-features cache file.

    Configuration-specific path under ABCD_CACHE_DIR, or next to the CSV.
    The paper runner additionally binds a run to the input's full SHA-256.
    """
    signature = hashlib.sha256(json.dumps(
        asdict(config or ABCDDataConfig()), sort_keys=True
    ).encode()).hexdigest()[:16]
    source = Path(csv_path).resolve()
    cache_dir = os.environ.get("ABCD_CACHE_DIR")
    if cache_dir:
        source_key = hashlib.sha256(str(source).encode()).hexdigest()[:12]
        return str(Path(cache_dir) / f"{source.stem}_{source_key}_preprocessed_{signature}.npz")
    return str(source.with_name(f"{source.stem}_preprocessed_{signature}.npz"))


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ABCDDataConfig:
    """Column-name and preprocessing configuration for the real ABCD CSV."""
    # ── Required column names ─────────────────────────────────────────────
    id_col:   str = "participant_id"
    time_col: str = "session_id"
    y_col:    str = "AlcoholSips_Ever"   # backward-compat single-Y
    y_cols:   List[str] = field(
        default_factory=lambda: ["AlcoholSips_Ever", "Alcohol_Ever", "Marijuana_Ever"]
    )

    # ── Feature detection ────────────────────────────────────────────────
    # Z-features (continuous, FIML-imputed)
    feature_cols:   Optional[List[str]] = None
    feature_prefix: str = "Z"
    # Demographic features (any Demograph_ column, carry-forward from baseline, no FIML)
    demo_prefix:  str = "Demograph_"
    demo_exclude: List[str] = field(
        default_factory=lambda: ["Demograph_NonHispanic_White"]
    ) # not excluded for graph construction
    demo_expand: List[str] = field(
        default_factory=lambda: ["Demograph_ChildSex"]
    ) # to expand to one-hot encoding, only for graph construction

    # ── Missing-value handling (FIML, Z-features only) ────────────────────
    max_miss_frac: float = 0.80

    # ── Graph construction (used when graphs are built inline, rarely) ────
    graph_method:  str   = "school"
    knn_k:         int   = 10
    graph_density: float = 0.01
    school_col: str = "ab_g_dyn__design_id__school"
    site_col:   str = "ab_g_dyn__design_site"
    family_col: str = "ab_g_stc__design_id__fam"
    id_missing_values: List[str] = field(
        default_factory=lambda: [
            "na", "n/a", "nan", "none", "null", "missing", "unknown", "unk", ".", "-", "--"
        ]
    )
    id_graph_max_group_size: Dict[str, int] = field(
        default_factory=lambda: {"fam": 25}
    )

    # ── Wave / temporal handling ──────────────────────────────────────────
    baseline_time:  int = 1
    max_time:       int = 10
    time_label_map: Optional[Dict[str, int]] = None

    # ── Misc ──────────────────────────────────────────────────────────────
    seed: int = 42


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class ABCDRealDataset(Dataset):
    """
    Loads the ABCD CSV and exposes tensors for both tasks.

    Attributes
    ----------
    X_cross    : FloatTensor (N, F)   — baseline features (Task 1 input)
    X_temporal : FloatTensor (N, T, F)— longitudinal features (Task 2 input)
    y_dict     : {outcome: LongTensor (N,)}
    feature_names : List[str]         — F feature column names
    demo_feature_mask : np.ndarray bool (F,) — True for demographic (binary) features
    n_timesteps : int                 — T
    individual_ids : List[str]        — N individual IDs
    """

    def __init__(
        self,
        csv_path: str,
        config: Optional[ABCDDataConfig] = None,
        task: str = "cross_sectional",
        external_adj: Optional[sp.csr_matrix] = None,
    ):
        self.config = config or ABCDDataConfig()
        self.task   = task
        np.random.seed(self.config.seed)

        cache_path = _preprocess_cache_path(csv_path, self.config)
        stat = Path(csv_path).stat()
        self._cache_identity = json.dumps({
            "format": 2, "csv": str(Path(csv_path).resolve()),
            "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "config": asdict(self.config),
        }, sort_keys=True)
        fresh = False
        if os.path.exists(cache_path):
            try:
                with np.load(cache_path, allow_pickle=False) as cached:
                    fresh = str(cached["cache_identity"].item()) == self._cache_identity
            except (OSError, ValueError, KeyError):
                pass
        if fresh:
            print(f"[ABCDRealDataset] Loading preprocessed cache → {cache_path}")
            self._load_cache(cache_path)
            self._raw_df = self._load_csv(csv_path)
        else:
            df = self._load_csv(csv_path)
            self._parse(df)
            self._raw_df = df
            self._save_cache(cache_path)

        if external_adj is not None:
            self.adj = external_adj
            self._graph_method_used = "external"
        else:
            self.adj = self._build_adj()
            self._graph_method_used = self.config.graph_method

    # ------------------------------------------------------------------
    # Loading & parsing
    # ------------------------------------------------------------------

    def _load_csv(self, csv_path: str) -> pd.DataFrame:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"ABCD CSV not found: {csv_path}")
        df = pd.read_csv(path, low_memory=False)
        print(f"[ABCDRealDataset] Loaded {len(df)} rows × {df.shape[1]} cols from {path.name}")
        return df

    def _parse(self, df: pd.DataFrame):
        cfg = self.config

        # ── Validate required columns ─────────────────────────────────────
        for col in [cfg.id_col, cfg.time_col]:
            if col not in df.columns:
                raise ValueError(f"Column '{col}' not found in CSV.")

        # ── Remap / coerce time ───────────────────────────────────────────
        if cfg.time_label_map is not None:
            df = df.copy()
            df[cfg.time_col] = df[cfg.time_col].map(cfg.time_label_map)
        df = df.copy()
        df[cfg.time_col] = pd.to_numeric(df[cfg.time_col], errors="coerce")
        df = df.dropna(subset=[cfg.time_col])
        df[cfg.time_col] = df[cfg.time_col].astype(int)

        # ── Outcome columns ───────────────────────────────────────────────
        _PRIMARIES = ["AlcoholSips_Ever", "Alcohol_Ever", "Marijuana_Ever"]
        y_cols_needed = list(cfg.y_cols)
        if not y_cols_needed or all(c == "Substance_Ever" for c in y_cols_needed):
            y_cols_needed = _PRIMARIES

        outcome_cols = [c for c in y_cols_needed if c in df.columns]
        if not outcome_cols:
            raise ValueError(f"None of y_cols {cfg.y_cols} found in CSV.")

        df = df.sort_values([cfg.id_col, cfg.time_col])
        for yc in outcome_cols:
            df[yc] = pd.to_numeric(df[yc], errors="coerce").fillna(0).astype(int)
            df[yc] = df.groupby(cfg.id_col)[yc].cummax()

        if "Substance_Ever" not in df.columns:
            df["Substance_Ever"] = df[outcome_cols].max(axis=1).astype(int)
            df["Substance_Ever"] = df.groupby(cfg.id_col)["Substance_Ever"].cummax()
        else:
            df["Substance_Ever"] = pd.to_numeric(df["Substance_Ever"], errors="coerce").fillna(0).astype(int)
            df["Substance_Ever"] = df.groupby(cfg.id_col)["Substance_Ever"].cummax()

        all_outcome_cols = outcome_cols + ["Substance_Ever"]
        self.outcome_cols = all_outcome_cols

        # ── Feature column detection ──────────────────────────────────────
        meta_cols = {cfg.id_col, cfg.time_col, cfg.school_col,
                     cfg.site_col, cfg.family_col} | set(all_outcome_cols)

        # (a) Z-features: continuous, FIML-imputed
        if cfg.feature_cols is not None:
            z_cols = [c for c in cfg.feature_cols if c in df.columns]
        elif cfg.feature_prefix:
            z_cols = [c for c in df.columns
                      if c.startswith(cfg.feature_prefix) and c not in meta_cols]
        else:
            z_cols = [c for c in df.columns if c not in meta_cols]

        miss_z = df[z_cols].isnull().mean()
        z_cols = [c for c in z_cols if miss_z[c] <= cfg.max_miss_frac]

        # (b1) Demographic features for training: any Demograph_ column (binary or not), carry-forward
        #     (no FIML). The binary check was removed — real data may have non-binary
        #     values (e.g. ordinal codes). All Demograph_ columns are included except
        #     those in demo_exclude and those already captured as Z-features.
        demo_cols = []
        if cfg.demo_prefix:
            for c in df.columns:
                if (c.startswith(cfg.demo_prefix)
                        and c not in meta_cols
                        and c not in set(cfg.demo_exclude)
                        and c not in set(z_cols)):       # skip if already a Z-feature
                    demo_cols.append(c)

        feat_cols = z_cols + demo_cols
        n_demo = len(demo_cols)
        print(f"[ABCDRealDataset] Features: {len(z_cols)} Z + {n_demo} demographic = {len(feat_cols)} total")
        print(f"  Dropped Z cols with >{cfg.max_miss_frac*100:.0f}% missing: "
              f"{(miss_z > cfg.max_miss_frac).sum()}")
        if cfg.demo_exclude:
            print(f"  Excluded demographic: {cfg.demo_exclude}")
        self.feature_names = feat_cols
        # Boolean mask: True for demographic features
        self.demo_feature_mask = np.array(
            [False] * len(z_cols) + [True] * n_demo, dtype=bool
        )

        # (b2) Demographic features for graph construction: any Demograph_ column (binary or not), carry-forward
        #     (no FIML). The binary check was removed — real data may have non-binary
        #     values (e.g. ordinal codes). All Demograph_ columns are included except
        #     those those already captured as Z-features. We additionally expand columns of binary one-hot.
        demo_cols_graph_con = []
        df_graph_con = df.copy()
        if cfg.demo_prefix:
            for c in df_graph_con.columns:
                if (c.startswith(cfg.demo_prefix)
                        and c not in meta_cols
                        and c not in set(z_cols)):       # skip if already a Z-feature
                    if c in set(cfg.demo_expand): # hard-codede for Sex now
                        # current location of the original column
                        idx = df_graph_con.columns.get_loc(c)

                        male_col = f"{c}_Male"
                        female_col = f"{c}_Female"

                        # create the two new columns
                        df_graph_con.insert(idx, male_col, (df_graph_con[c] == 1).astype(int))
                        df_graph_con.insert(idx + 1, female_col, (df_graph_con[c] == 0).astype(int))

                        # remove the original single column
                        df_graph_con.drop(columns=[c], inplace=True)

                        # record the expanded columns
                        demo_cols_graph_con.extend([male_col, female_col])
                    else:
                        demo_cols_graph_con.append(c)



        feat_cols_graph_con = z_cols + demo_cols_graph_con
        n_demo_graph_con = len(demo_cols_graph_con)
        print(f"[ABCDRealDataset] Features for graph construction: {len(z_cols)} Z + {n_demo_graph_con} demographic = {len(feat_cols_graph_con)} total")
        print(f"  Dropped Z cols with >{cfg.max_miss_frac*100:.0f}% missing: "
              f"{(miss_z > cfg.max_miss_frac).sum()}")
        if cfg.demo_expand:
            print(f"  Expanded demographic: {cfg.demo_expand}")
        self.feature_names_graph_con = feat_cols_graph_con
        # Boolean mask: True for demographic features
        self.demo_feature_mask_graph_con = np.array(
            [False] * len(z_cols) + [True] * n_demo_graph_con, dtype=bool
        )

        # ── Individual roster ─────────────────────────────────────────────
        has_y = df.groupby(cfg.id_col)[all_outcome_cols[0]].count() > 0
        ids   = list(has_y[has_y].index)
        df    = df[df[cfg.id_col].isin(ids)]
        df_graph_con    = df_graph_con[df_graph_con[cfg.id_col].isin(ids)]
        N     = len(ids)
        F     = len(feat_cols)
        F_graph_con = len(feat_cols_graph_con)
        id_to_row = {uid: i for i, uid in enumerate(ids)}
        self.individual_ids = ids

        # ── Session grid ──────────────────────────────────────────────────
        T         = cfg.max_time
        all_times = list(range(1, T + 1))
        time_to_idx = {t: t - 1 for t in all_times}

        last_sess = df.groupby(cfg.id_col)[cfg.time_col].max().to_dict()
        self.last_session = np.array(
            [last_sess.get(uid, T) for uid in ids], dtype=np.int64
        )

        # ── Build raw feature array (N, T, F) for training and (N, T, F_graph_con) for graph construction — vectorized ───────────────
        X_raw = np.full((N, T, F), np.nan, dtype=np.float32)
        X_raw_graph_con = np.full((N, T, F_graph_con), np.nan, dtype=np.float32)
        Y_raw: Dict[str, np.ndarray] = {
            yc: np.full((N, T), np.nan, dtype=np.float32)
            for yc in all_outcome_cols
        }

        row_i  = df[cfg.id_col].map(id_to_row)
        row_ti = df[cfg.time_col].map(time_to_idx)
        valid  = row_i.notna() & row_ti.notna()
        df_v   = df[valid]
        df_v_graph_con = df_graph_con[valid]
        i_idx  = row_i[valid].values.astype(np.int32)
        ti_idx = row_ti[valid].values.astype(np.int32)

        feat_block = df_v[feat_cols].apply(pd.to_numeric, errors="coerce")
        n_coerced  = feat_block.isna().sum().sum() - df_v[feat_cols].isna().sum().sum()
        if n_coerced > 0:
            print(f"  Coerced {int(n_coerced)} non-numeric feature values → NaN")
        X_raw[i_idx, ti_idx, :] = feat_block.to_numpy(dtype=np.float32, na_value=np.nan)
        feat_block_graph_con = df_v_graph_con[feat_cols_graph_con].apply(pd.to_numeric, errors="coerce")
        n_coerced_graph_con  = feat_block_graph_con.isna().sum().sum() - df_v_graph_con[feat_cols_graph_con].isna().sum().sum()
        if n_coerced_graph_con > 0:
            print(f"  Coerced {int(n_coerced_graph_con)} non-numeric feature values → NaN")
        X_raw_graph_con[i_idx, ti_idx, :] = feat_block_graph_con.to_numpy(dtype=np.float32, na_value=np.nan)

        for yc in all_outcome_cols:
            Y_raw[yc][i_idx, ti_idx] = df_v[yc].values.astype(np.float32)


        # ── Demographic forward-fill from baseline ────────────────────────
        # Binary demographic features do not change over time.
        # Carry the baseline (t=0) value forward; bfill handles individuals
        # whose baseline session is missing.
        if n_demo > 0:
            demo_slice = X_raw[:, :, len(z_cols):]    # (N, T, n_demo)
            for i in range(N):
                demo_i = pd.DataFrame(demo_slice[i])   # (T, n_demo)
                demo_i.ffill(inplace=True)
                demo_i.bfill(inplace=True)
                demo_slice[i] = demo_i.values
            X_raw[:, :, len(z_cols):] = demo_slice

        if n_demo_graph_con > 0:
            demo_slice_graph_con = X_raw_graph_con[:, :, len(z_cols):]    # (N, T, n_demo_graph_con)
            for i in range(N):
                demo_i = pd.DataFrame(demo_slice_graph_con[i])   # (T, n_demo_graph_con)
                demo_i.ffill(inplace=True)
                demo_i.bfill(inplace=True)
                demo_slice_graph_con[i] = demo_i.values
            X_raw_graph_con[:, :, len(z_cols):] = demo_slice_graph_con

        self._X_raw_graph_con = X_raw_graph_con   # kept for graph building (pre-imputation)
        self._X_raw = X_raw # kept for some mean imputation (pre-imputation)
        self._Y_raw = Y_raw

        # ── Y: latest observed value per individual ───────────────────────
        last_ti = np.array([time_to_idx.get(int(s), T - 1)
                             for s in self.last_session], dtype=np.int32)
        Y_latest: Dict[str, np.ndarray] = {}
        for yc in all_outcome_cols:
            vals = Y_raw[yc][np.arange(N), last_ti]
            Y_latest[yc] = np.where(np.isnan(vals), 0, vals).astype(np.int64)

        self.y_dict = {yc: torch.LongTensor(arr) for yc, arr in Y_latest.items()}
        self.y      = self.y_dict[all_outcome_cols[0]]

        # ── Imputed tensors ───────────────────────────────────────────────
        # X_cross: baseline features (Task 1 input)
        baseline_idx = time_to_idx.get(cfg.baseline_time, 0)
        X_base = X_raw[:, baseline_idx, :].copy()
        X_base = self._impute_2d_z(X_base, z_end=len(z_cols))
        self.X_cross = torch.FloatTensor(X_base)      # (N, F)

        # X_temporal: all waves, z-features FIML-imputed per wave (demo already filled)
        X_temp = X_raw.copy()
        # First: within-individual forward/backward fill of Z-features
        for i in range(N):
            df_i = pd.DataFrame(X_temp[i, :, :len(z_cols)], columns=z_cols)
            df_i.ffill(inplace=True); df_i.bfill(inplace=True)
            X_temp[i, :, :len(z_cols)] = df_i.values

        global_col_mean = np.nanmean(X_raw[:, :, :len(z_cols)].reshape(-1, len(z_cols)), axis=0)
        global_col_mean[np.isnan(global_col_mean)] = 0.0
        _global_fiml = FIMLImputer(max_iter=500, ridge=0.05)

        for t in range(T):
            sl_z = X_temp[:, t, :len(z_cols)]   # (N, n_z) view
            if not np.isnan(sl_z).any():
                continue
            all_nan_in_wave = np.all(np.isnan(sl_z), axis=0)
            if all_nan_in_wave.any():
                sl_z[:, all_nan_in_wave] = global_col_mean[all_nan_in_wave]
            if np.isnan(sl_z).any():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    X_temp[:, t, :len(z_cols)] = _global_fiml.fit_transform(sl_z)

        self.X_temporal = torch.FloatTensor(X_temp)   # (N, T, F)
        self.n_timesteps = T

        print(f"[ABCDRealDataset] N={N}  T={T}  F={F}")
        for yc in all_outcome_cols:
            pc = int(Y_latest[yc].sum())
            print(f"  {yc}: {pc} positives ({100*pc/N:.1f}%)")

    @staticmethod
    def _impute_2d_z(X: np.ndarray, z_end: int) -> np.ndarray:
        """FIML imputation for a 2-D array, Z-features only; demographic columns untouched."""
        X = X.copy().astype(np.float64)
        Xz = X[:, :z_end]
        all_nan = np.all(np.isnan(Xz), axis=0)
        Xz[:, all_nan] = 0.0
        imp = FIMLImputer(max_iter=500, ridge=0.05)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            X[:, :z_end] = imp.fit_transform(Xz)
        return X

    # ------------------------------------------------------------------
    # Cache
    # ------------------------------------------------------------------

    def _save_cache(self, path: str):
        n_z = int((~self.demo_feature_mask).sum())
        save_dict = {
            "cache_identity": self._cache_identity,
            "_X_raw":           self._X_raw,
            "_X_raw_graph_con": self._X_raw_graph_con,
            "X_temporal":       self.X_temporal.numpy(),
            "X_cross":          self.X_cross.numpy(),
            "last_session":     self.last_session,
            "individual_ids":   np.array(self.individual_ids, dtype=object),
            "feature_names":    np.array(self.feature_names,  dtype=object),
            "demo_feature_mask": self.demo_feature_mask.astype(np.uint8),
            "outcome_cols":     np.array(self.outcome_cols,   dtype=object),
            "n_timesteps":      np.array([self.n_timesteps]),
            "n_z_features":     np.array([n_z]),
        }
        for yc, t in self.y_dict.items():
            save_dict[f"y_{yc}"] = t.numpy()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=Path(path).parent, suffix=".npz", delete=False) as tmp:
            temp_path = tmp.name
        try:
            np.savez_compressed(temp_path, **save_dict)
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        size_mb = os.path.getsize(path) / 1e6
        print(f"  [Cache] Saved {size_mb:.0f} MB → {path}")

    def _load_cache(self, path: str):
        data = np.load(path, allow_pickle=True)
        self._X_raw          = data["_X_raw"]
        self.X_temporal      = torch.FloatTensor(data["X_temporal"])
        self._X_raw_graph_con= data["_X_raw_graph_con"]
        self.X_cross         = torch.FloatTensor(data["X_cross"])
        self.last_session    = data["last_session"]
        self.individual_ids  = list(data["individual_ids"])
        self.feature_names   = list(data["feature_names"])
        self.demo_feature_mask = data["demo_feature_mask"].astype(bool)
        self.outcome_cols    = list(data["outcome_cols"])
        self.n_timesteps     = int(data["n_timesteps"][0])
        self.y_dict = {}
        for key in data.files:
            if key.startswith("y_"):
                yc = key[2:]
                self.y_dict[yc] = torch.LongTensor(data[key])
        self.y = self.y_dict[self.outcome_cols[0]] if self.outcome_cols else None
        N = len(self.individual_ids)
        F = len(self.feature_names)
        T = self.n_timesteps
        n_z = int(data["n_z_features"][0]) if "n_z_features" in data.files else int((~self.demo_feature_mask).sum())
        print(f"  [Cache] Loaded N={N}  T={T}  F={F}  (Z={n_z}, demo={F-n_z})")

    # ------------------------------------------------------------------
    # Task-data accessors
    # ------------------------------------------------------------------

    def get_task1_data(self, y_name: str):
        if y_name not in self.y_dict:
            raise KeyError(f"Outcome '{y_name}' not loaded. Available: {list(self.y_dict)}")
        return self.X_cross, self.y_dict[y_name]

    def get_task2_data(self, y_name: str):
        if y_name not in self.y_dict:
            raise KeyError(f"Outcome '{y_name}' not loaded. Available: {list(self.y_dict)}")
        X_prev = self.X_temporal[:, :-1, :]   # (N, T-1, F)
        return X_prev, self.y_dict[y_name]

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    _ID_PARTS = ("school", "site", "fam")

    def _build_adj(self) -> Optional[sp.csr_matrix]:
        cfg    = self.config
        method = cfg.graph_method.lower()
        if method == "none":
            return None
        if method == "knn":
            adj = self._build_knn_adj(self._X_raw_graph_con[:, 0, :], cfg.knn_k)
        elif method == "knn_sym":
            adj = self._build_knn_sym_adj(self._X_raw_graph_con[:, 0, :], cfg.knn_k)
        elif method == "cosine":
            adj = self._build_cosine_adj(self._X_raw_graph_con[:, 0, :], cfg.graph_density)
        elif self._is_id_combo(method):
            parts = [p for p in self._ID_PARTS if p in method.split("_")]
            adj   = self._build_id_combo_adj(parts)
        else:
            raise ValueError(f"Unknown graph_method '{cfg.graph_method}'.")
        n_edges  = adj.nnz
        mean_deg = n_edges / len(self.individual_ids)
        print(f"  [Graph] '{method}'  edges={n_edges}  mean_degree={mean_deg:.1f}")
        return adj

    @staticmethod
    def _is_id_combo(method: str) -> bool:
        parts = method.split("_")
        valid = {"school", "site", "fam"}
        return len(parts) > 0 and all(p in valid for p in parts)

    def _build_id_combo_adj(
        self, parts: List[str], wave: Optional[int] = None
    ) -> sp.csr_matrix:
        """
        Build an ID-combo adjacency matrix.

        Parameters
        ----------
        parts : list of {"school", "site", "fam"} — which ID columns to union
        wave  : session_id (1-indexed) to use for ID lookup, or None to use the
                most-common ID across all waves (mode).  Pass a wave index to
                capture that participants may have moved between schools/sites.
        """
        cfg = self.config
        N   = len(self.individual_ids)
        part_col = {"school": cfg.school_col, "site": cfg.site_col, "fam": cfg.family_col}

        # School/site/family IDs are sparse in later waves in some ABCD exports.
        # Carry the last observed ID forward within participant before selecting
        # a wave, so a missing later-wave ID does not collapse that node to only
        # a self-loop.  Baseline-missing IDs remain missing.
        df = getattr(self, "_id_graph_df_ffill", None)
        if df is None:
            id_cols = [c for c in part_col.values() if c in self._raw_df.columns]
            keep_cols = [cfg.id_col, cfg.time_col] + id_cols
            df = self._raw_df.loc[:, keep_cols].copy()
            if id_cols:
                missing_tokens = {
                    str(v).strip().lower()
                    for v in getattr(cfg, "id_missing_values", [])
                }
                df = df.sort_values([cfg.id_col, cfg.time_col])
                for col in id_cols:
                    if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
                        cleaned = df[col].where(df[col].isna(), df[col].astype(str).str.strip())
                        invalid = cleaned.astype(str).str.lower().isin(missing_tokens)
                        df[col] = cleaned.mask(invalid, np.nan)
                    df[col] = df.groupby(cfg.id_col, sort=False)[col].ffill()
            self._id_graph_df_ffill = df

        # Select the latest observed row at or before the requested wave. This
        # handles both missing ID cells and entirely absent later-wave rows.
        if wave is not None:
            df = df[df[cfg.time_col] <= wave]
            if not df.empty:
                df = (
                    df.sort_values([cfg.id_col, cfg.time_col])
                    .groupby(cfg.id_col, sort=False)
                    .tail(1)
                )

        W = sp.csr_matrix((N, N), dtype=np.float32)
        for part in parts:
            col = part_col[part]
            if col not in df.columns:
                warnings.warn(f"[Graph] column '{col}' not found – skipping '{part}'.")
                continue
            grp_by_id = (
                df.groupby(cfg.id_col)[col]
                .agg(lambda s: s.dropna().mode().iloc[0] if s.notna().any() else None)
            )
            grp_ids = np.array([grp_by_id.get(uid) for uid in self.individual_ids], dtype=object)

            max_sizes = getattr(cfg, "id_graph_max_group_size", {}) or {}
            max_group_size = max_sizes.get("fam") if part == "fam" else None
            if max_group_size:
                present = [g for g in grp_ids if g is not None and pd.notna(g)]
                if present:
                    counts = pd.Series(present).value_counts(dropna=True)
                    too_large = set(counts[counts > max_group_size].index.tolist())
                    if too_large:
                        largest = int(counts.loc[list(too_large)].max())
                        warnings.warn(
                            f"[Graph] Treating {len(too_large)} '{part}' ID value(s) as missing "
                            f"because group size exceeds {max_group_size} "
                            f"(largest={largest}, wave={wave})."
                        )
                        grp_ids = np.array(
                            [None if g in too_large else g for g in grp_ids],
                            dtype=object,
                        )

            rows_k, cols_k = [], []
            # np.unique fails on arrays of None; filter first
            unique_grps = list(dict.fromkeys(g for g in grp_ids if g is not None and pd.notna(g)))
            for grp in unique_grps:
                members = np.where(grp_ids == grp)[0]
                if len(members) < 2:
                    continue
                ii, jj = np.triu_indices(len(members), k=1)
                rows_k.extend(members[ii].tolist()); cols_k.extend(members[jj].tolist())
                rows_k.extend(members[jj].tolist()); cols_k.extend(members[ii].tolist())
            if rows_k:
                A_k = sp.csr_matrix(
                    (np.ones(len(rows_k), dtype=np.float32), (rows_k, cols_k)), shape=(N, N)
                )
                W = W + (A_k > 0).astype(np.float32)
        if W.nnz == 0:
            warnings.warn(
                f"ID-combo graph has no edges (wave={wave}). "
                "Check column names or wave coverage."
            )
            return _add_selfloop_row_normalize(sp.eye(N, format="csr", dtype=np.float32))
        return _add_selfloop_row_normalize(W)

    @staticmethod
    def _build_cosine_adj(X_raw: np.ndarray, density: float) -> sp.csr_matrix:
        """Masked cosine similarity graph with self-loops + row-normalization."""
        N, F = X_raw.shape
        X_0  = X_raw.astype(np.float64).copy(); X_0[np.isnan(X_0)] = 0.0
        O    = (~np.isnan(X_raw)).astype(np.float64)
        X_sq = X_0 ** 2
        num  = X_0 @ X_0.T
        D    = X_sq @ O.T
        denom = np.sqrt(D * D.T); denom[denom == 0.0] = 1.0
        sim  = (num / denom).astype(np.float32)
        np.fill_diagonal(sim, 0.0)

        density  = float(np.clip(density, 1e-6, 1.0))
        n_pairs  = N * (N - 1) // 2
        n_keep   = max(1, int(np.ceil(density * n_pairs)))
        upper_vals = sim[np.triu_indices(N, k=1)]
        threshold  = -np.inf if n_keep >= len(upper_vals) \
                     else float(np.partition(upper_vals, -n_keep)[-n_keep])

        r_upper, c_upper = np.where(np.triu(sim, k=1) >= threshold)
        rows = np.concatenate([r_upper, c_upper])
        cols = np.concatenate([c_upper, r_upper])
        adj  = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(N, N)
        )
        adj = (adj > 0).astype(np.float32)
        return _add_selfloop_row_normalize(adj)

    @staticmethod
    def _build_knn_adj(X_raw: np.ndarray, k: int) -> sp.csr_matrix:
        """
        Directed masked k-NN graph with self-loops + row-normalization.

        The graph is intentionally directed: each node i keeps its k nearest
        neighbors (rows of the adjacency), but the columns (who points to i)
        may differ.  Row-normalization distributes equal weight to each of the
        k chosen neighbors.  The k nearest are determined by masked Euclidean
        distance over jointly-observed features.
        """
        N, F = X_raw.shape
        X_0  = X_raw.astype(np.float64).copy(); X_0[np.isnan(X_0)] = 0.0
        O    = (~np.isnan(X_raw)).astype(np.float64)
        X_sq = X_0 ** 2
        A     = X_sq @ O.T
        D2    = A + A.T - 2.0 * (X_0 @ X_0.T)
        n_obs = O @ O.T
        D2   /= np.maximum(n_obs, 1.0)
        D2    = np.maximum(D2, 0.0)
        D2[n_obs == 0] = np.inf
        np.fill_diagonal(D2, np.inf)

        k_actual = min(k, N - 1)
        nn_idx   = np.argpartition(D2, k_actual, axis=1)[:, :k_actual]

        # Directed: only forward edges (row → col); no symmetrization
        row_idx = np.repeat(np.arange(N), k_actual)
        col_idx = nn_idx.flatten()
        adj = sp.csr_matrix(
            (np.ones(len(row_idx), dtype=np.float32), (row_idx, col_idx)),
            shape=(N, N),
        )
        adj = (adj > 0).astype(np.float32)
        return _add_selfloop_row_normalize(adj)

    @staticmethod
    def _build_knn_sym_adj(X_raw: np.ndarray, k: int) -> sp.csr_matrix:
        """
        Symmetric masked k-NN graph with self-loops + row-normalization.

        Each node first chooses its k nearest neighbors using the same masked
        Euclidean distance as _build_knn_adj. The edge support is then
        symmetrized: if i chooses j, both i -> j and j -> i are present.
        """
        N, F = X_raw.shape
        X_0  = X_raw.astype(np.float64).copy(); X_0[np.isnan(X_0)] = 0.0
        O    = (~np.isnan(X_raw)).astype(np.float64)
        X_sq = X_0 ** 2
        A     = X_sq @ O.T
        D2    = A + A.T - 2.0 * (X_0 @ X_0.T)
        n_obs = O @ O.T
        D2   /= np.maximum(n_obs, 1.0)
        D2    = np.maximum(D2, 0.0)
        D2[n_obs == 0] = np.inf
        np.fill_diagonal(D2, np.inf)

        k_actual = min(k, N - 1)
        nn_idx   = np.argpartition(D2, k_actual, axis=1)[:, :k_actual]

        row_idx = np.repeat(np.arange(N), k_actual)
        col_idx = nn_idx.flatten()
        rows = np.concatenate([row_idx, col_idx])
        cols = np.concatenate([col_idx, row_idx])
        adj = sp.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(N, N),
        )
        adj = (adj > 0).astype(np.float32)
        return _add_selfloop_row_normalize(adj)

    # ------------------------------------------------------------------
    # Public utilities
    # ------------------------------------------------------------------

    def get_adjacency_dense(self):
        if self.adj is None:
            return None
        return torch.FloatTensor(self.adj.toarray())

    def get_edge_index(self):
        if self.adj is None:
            return None
        coo = self.adj.tocoo()
        edge_index  = torch.LongTensor(np.vstack([coo.row, coo.col]))
        edge_weight = torch.FloatTensor(coo.data)
        return edge_index, edge_weight

    def get_splits(
        self,
        train_ratio: float = 0.70,
        val_ratio:   float = 0.15,
        seed: int = 0,
        stratify: bool = True,
    ) -> Dict[str, torch.LongTensor]:
        from sklearn.model_selection import train_test_split
        N   = len(self.individual_ids)
        idx = np.arange(N)
        y_np = self.y.numpy()
        strat = y_np if stratify else None
        idx_train, idx_test = train_test_split(
            idx, test_size=1 - train_ratio, random_state=seed, stratify=strat
        )
        val_frac = val_ratio / (1 - train_ratio)
        strat2 = y_np[idx_test] if stratify else None
        idx_val, idx_test = train_test_split(
            idx_test, test_size=1 - val_frac, random_state=seed, stratify=strat2
        )
        return {"train": torch.LongTensor(idx_train),
                "val":   torch.LongTensor(idx_val),
                "test":  torch.LongTensor(idx_test)}

    def summary(self):
        N  = len(self.individual_ids)
        T  = self.n_timesteps
        F  = self.X_cross.shape[1]
        print("=" * 50)
        print("ABCD Real Dataset Summary")
        print("=" * 50)
        print(f"Individuals : {N}")
        print(f"Timepoints  : {T}")
        print(f"Features    : {F}  (Z={int((~self.demo_feature_mask).sum())}, demo={int(self.demo_feature_mask.sum())})")
        for yc in self.outcome_cols:
            if yc in self.y_dict:
                pc = int(self.y_dict[yc].sum())
                print(f"  {yc}: {pc} ({100*pc/N:.1f}%)")
        print("=" * 50)

    def __len__(self):
        return len(self.individual_ids)

    def __getitem__(self, idx):
        if self.task == "temporal":
            return self.X_temporal[idx], self.y[idx]
        return self.X_cross[idx], self.y[idx]


# ---------------------------------------------------------------------------
# Shared graph helper: add self-loop then row-normalize
# ---------------------------------------------------------------------------

def _add_selfloop_row_normalize(A: sp.csr_matrix) -> sp.csr_matrix:
    """A ← A + I, then row-normalize (D̃⁻¹ Ã)."""
    N = A.shape[0]
    A_loop = A + sp.eye(N, format="csr", dtype=np.float32)
    row_sums = np.array(A_loop.sum(axis=1)).flatten()
    row_sums[row_sums == 0] = 1.0
    return A_loop.multiply(1.0 / row_sums[:, None]).tocsr()


# ---------------------------------------------------------------------------
# Per-fold imputation helper for sklearn pipelines
# ---------------------------------------------------------------------------

def impute_fold(
    X_train: np.ndarray,
    X_test:  np.ndarray,
    max_miss_frac: float = 0.60,
    fiml_kwargs: dict = None,
    demo_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Drop high-missingness Z-columns (judged on training split only),
    then apply FIML imputation to Z-features only.
    Demographic features (demo_mask=True) are passed through as-is
    since they are already forward-filled and require no imputation.

    Returns
    -------
    X_train_imp, X_test_imp : imputed float32 arrays
    keep_idx                : column indices retained
    """
    F = X_train.shape[1]
    if demo_mask is None:
        demo_mask = np.zeros(F, dtype=bool)

    z_mask = ~demo_mask
    z_idx  = np.where(z_mask)[0]
    d_idx  = np.where(demo_mask)[0]

    # Filter Z-features by missingness
    miss = np.isnan(X_train[:, z_idx]).mean(axis=0)
    keep_z_local = np.where(miss <= max_miss_frac)[0]   # indices within z_idx
    keep_z_global = z_idx[keep_z_local]                  # global column indices

    # All demographic features are kept
    keep_idx = np.concatenate([keep_z_global, d_idx])
    keep_idx = np.sort(keep_idx)

    # Fit FIML only on Z columns of training data
    z_keep_in_keep = np.where(~demo_mask[keep_idx])[0]   # positions of Z in keep_idx
    d_keep_in_keep = np.where( demo_mask[keep_idx])[0]   # positions of demo in keep_idx
    imp = FIMLImputer(**(fiml_kwargs or {}))
    imp.fit(X_train[:, keep_idx][:, z_keep_in_keep])

    # Precompute training-set column means for demographic fallback fill.
    # Carry-forward leaves NaN for individuals who have no demographic data at
    # any wave; mean-fill is the correct fallback (no FIML on demo features).
    demo_tr_means = np.zeros(len(d_keep_in_keep), dtype=np.float32)
    if len(d_keep_in_keep) > 0:
        demo_tr_vals = X_train[:, keep_idx][:, d_keep_in_keep].astype(np.float32)
        col_means = np.nanmean(demo_tr_vals, axis=0)
        demo_tr_means = np.where(np.isnan(col_means), 0.0, col_means)

    def _apply(X):
        out = X[:, keep_idx].copy().astype(np.float64)
        out[:, z_keep_in_keep] = imp.transform(out[:, z_keep_in_keep])
        # Fill any remaining NaN in Z positions (FIML edge-cases) with 0
        if np.isnan(out[:, z_keep_in_keep]).any():
            z_block = out[:, z_keep_in_keep]
            z_block[np.isnan(z_block)] = 0.0
            out[:, z_keep_in_keep] = z_block
        # Fill NaN in demographic positions with training mean
        if len(d_keep_in_keep) > 0:
            d_block = out[:, d_keep_in_keep]
            for j, col_mean in enumerate(demo_tr_means):
                nan_rows = np.isnan(d_block[:, j])
                if nan_rows.any():
                    d_block[nan_rows, j] = col_mean
            out[:, d_keep_in_keep] = d_block
        return out.astype(np.float32)

    return _apply(X_train), _apply(X_test), keep_idx
