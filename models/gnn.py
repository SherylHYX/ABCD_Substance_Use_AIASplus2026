"""
Graph Neural Network models for peer-influence modeling.

Implemented in pure PyTorch (no PyG dependency).

Adjacency convention (IMPORTANT)
---------------------------------
Every adjacency matrix passed to GCNLayer / StaticGCN / TemporalGCN MUST be
self-loop-augmented and row-normalized:

    Ã = A + I                   (add self-loop so node attends to itself)
    D̃ = diag(Ã 1)               (degree of augmented graph)
    A_norm = D̃⁻¹ Ã             (row-normalized; weight per neighbor = 1/degree)

PyG's GCNConv (Kipf & Welling, ICLR 2017) adds self-loops inside its forward()
pass by default (add_self_loops=True) and uses symmetric normalization
D̃⁻¹ᐟ² Ã D̃⁻¹ᐟ².  Here we use row-normalization (D̃⁻¹ Ã) and handle the
self-loop + normalization once at graph-construction time (in
``_add_selfloop_row_normalize`` in ``abcd_loader.py`` and
``experiments/build_graphs.py``), so each GCN forward pass is a single sparse
matmul with no extra bookkeeping.

The key invariant: every adj matrix stored in ``graphs/`` or passed at runtime
ALREADY contains self-loops and is row-normalized.  Do NOT pass a raw binary
adjacency here — the model will receive no self-information.

StaticGCN
---------
Single-timestep GCN: models how peer networks shape contemporaneous
substance-use risk.

TemporalGCN  (T-GCN)
--------------------
At each wave, apply a shared-weight GCN spatial encoder, then update a GRU cell
to capture how peer-network embeddings evolve over developmental time.
Matches the T-GCN architecture (Zhao et al., 2019) adapted to ABCD.

``adj`` may be:
  - a single (N, N) sparse tensor — same graph at every timestep
  - a list of T sparse (N, N) tensors — one per wave (time-varying social context)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Union


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class GCNLayer(nn.Module):
    """
    Single graph-convolutional layer:
        h = ReLU( A_norm @ X @ W + b )

    REQUIREMENT: ``adj`` must be the self-loop-augmented, row-normalized
    adjacency  D̃⁻¹ (A + I).  This is identical to PyG's GCNConv with
    ``add_self_loops=True`` and row (not symmetric) normalization.
    Self-loops are added once during graph construction (see
    ``_add_selfloop_row_normalize`` in ``abcd_loader.py``); they are NOT
    added again here.
    """

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=bias)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        x   : (N, in_dim)
        adj : (N, N)  self-loop-augmented, row-normalized sparse OR dense tensor.
              Must satisfy: adj = D̃⁻¹ (A + I).
              For large N, pass as torch.sparse_coo_tensor to save memory.
        """
        if adj.is_sparse:
            agg = torch.spmm(adj, x)          # O(nnz × in_dim) — memory-efficient
        else:
            agg = adj @ x                     # dense matmul
        return F.relu(self.linear(agg))


# ---------------------------------------------------------------------------
# Static GCN
# ---------------------------------------------------------------------------

class StaticGCN(nn.Module):
    """
    Multi-layer GCN for a single timestep snapshot (Task 1).
    Captures how peer/neighborhood network structure shapes individual risk.

    Input  : x   (N, F)  — imputed, scaled features
             adj (N, N)  — self-loop-augmented, row-normalized adjacency
                           D̃⁻¹ (A + I). Must NOT be raw binary.
    Output : logits (N, output_dim)
    """

    def __init__(
        self,
        input_dim:  int,
        hidden_dim: int = 64,
        output_dim: int = 1,
        n_layers:   int = 2,
        dropout:    float = 0.10,
    ):
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (n_layers - 1) + [hidden_dim]
        self.gcn_layers = nn.ModuleList([
            GCNLayer(dims[i], dims[i + 1]) for i in range(n_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.head    = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        x:   torch.Tensor,    # (N, F)
        adj: torch.Tensor,    # (N, N)
    ) -> torch.Tensor:
        h = x
        for i, gcn in enumerate(self.gcn_layers):
            h = gcn(h, adj)
            if i < len(self.gcn_layers) - 1:
                h = self.dropout(h)
        return self.head(h).squeeze(-1)    # (N,)

    def get_embeddings(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Return penultimate-layer node embeddings (N, hidden_dim)."""
        h = x
        for gcn in self.gcn_layers:
            h = gcn(h, adj)
        return h


# ---------------------------------------------------------------------------
# Temporal GCN (T-GCN)
# ---------------------------------------------------------------------------

class TemporalGCN(nn.Module):
    """
    Temporal Graph Convolutional Network (T-GCN).

    At each wave t:
        spatial_t = GCN(A_t, x_t)           # peer-network message passing
        h_t       = GRU(spatial_t, h_{t-1}) # temporal state update

    ``adj`` may be:
      - a single sparse (N, N) tensor — same graph at every timestep
      - a list of T sparse (N, N) tensors — one per wave (time-varying)

    Every adj entry must be self-loop-augmented and row-normalized
    (D̃⁻¹ (A + I)), matching the convention documented on GCNLayer.

    Output per node per timestep:  logits (N, T)

    Tasks
    -----
    "temporal"   – predict substance-use probability at each wave
    "next_step"  – predict next-wave probability (use logit at t to predict y_{t+1})
    "trajectory" – classify overall trajectory from final hidden state
    """

    def __init__(
        self,
        input_dim:    int,
        hidden_dim:   int = 64,
        output_dim:   int = 1,
        n_gcn_layers: int = 2,
        n_timesteps:  int = 6,
        dropout:      float = 0.10,
        task:         str  = "temporal",
    ):
        super().__init__()
        self.hidden_dim  = hidden_dim
        self.n_timesteps = n_timesteps
        self.task        = task

        # Spatial encoder (shared weights across timesteps)
        dims = [input_dim] + [hidden_dim] * n_gcn_layers
        self.gcn_layers = nn.ModuleList([
            GCNLayer(dims[i], dims[i + 1]) for i in range(n_gcn_layers)
        ])
        self.dropout = nn.Dropout(dropout)

        # Temporal encoder
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)

        # Output head
        if task in ("temporal", "next_step"):
            self.head = nn.Linear(hidden_dim, output_dim)
        else:   # trajectory classification
            self.head = nn.Linear(hidden_dim, 3)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _gcn_encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Apply all GCN layers to get spatial embedding. x: (N, F) → (N, hidden)"""
        h = x
        for i, gcn in enumerate(self.gcn_layers):
            h = gcn(h, adj)
            if i < len(self.gcn_layers) - 1:
                h = self.dropout(h)
        return h

    def forward(
        self,
        x:   torch.Tensor,                              # (N, T, F)
        adj: Union[torch.Tensor, List[torch.Tensor]],   # single or list[T]
        return_embeddings: bool = False,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x   : (N, T, F)
        adj : single (N, N) sparse tensor — same graph every timestep
              OR list of T (N, N) sparse tensors — one per wave

        Returns
        -------
        logits : (N, T)  for temporal/next_step  |  (N, 3) for trajectory
        """
        if x.dim() == 3 and x.shape[1] == self.n_timesteps:
            N, T, F = x.shape
        else:
            raise ValueError(f"Expected x of shape (N, {self.n_timesteps}, F), got {x.shape}")

        h = torch.zeros(N, self.hidden_dim, device=x.device)
        all_h:     List[torch.Tensor] = []
        all_logit: List[torch.Tensor] = []

        for t in range(T):
            adj_t   = adj[t] if isinstance(adj, list) else adj
            spatial = self._gcn_encode(x[:, t, :], adj_t)  # (N, hidden)
            h       = self.gru(spatial, h)                   # (N, hidden)
            all_h.append(h)
            if self.task in ("temporal", "next_step"):
                all_logit.append(self.head(h).squeeze(-1))   # (N,)

        if self.task == "trajectory":
            return self.head(all_h[-1])     # (N, 3) from last hidden state

        logits = torch.stack(all_logit, dim=1)  # (N, T)
        return logits

    def get_embeddings(
        self,
        x:   torch.Tensor,
        adj: Union[torch.Tensor, List[torch.Tensor]],
    ) -> torch.Tensor:
        """Return GRU hidden states across all timesteps → (N, T, hidden_dim)."""
        N, T, _ = x.shape
        h = torch.zeros(N, self.hidden_dim, device=x.device)
        hs = []
        for t in range(T):
            adj_t   = adj[t] if isinstance(adj, list) else adj
            spatial = self._gcn_encode(x[:, t, :], adj_t)
            h       = self.gru(spatial, h)
            hs.append(h)
        return torch.stack(hs, dim=1)   # (N, T, hidden)

    # ------------------------------------------------------------------
    # Loss helpers
    # ------------------------------------------------------------------

    def loss_temporal(
        self,
        x: torch.Tensor,
        adj: Union[torch.Tensor, List[torch.Tensor]],
        y_prob: torch.Tensor,
    ) -> torch.Tensor:
        logits = self(x, adj)                              # (N, T)
        return F.binary_cross_entropy_with_logits(logits, y_prob)

    def loss_next_step(
        self,
        x: torch.Tensor,
        adj: Union[torch.Tensor, List[torch.Tensor]],
        y_prob: torch.Tensor,
    ) -> torch.Tensor:
        logits = self(x, adj)[:, :-1]                     # (N, T-1)
        target = y_prob[:, 1:]                             # (N, T-1)
        return F.binary_cross_entropy_with_logits(logits, target)

    def loss_trajectory(
        self,
        x: torch.Tensor,
        adj: Union[torch.Tensor, List[torch.Tensor]],
        y_cls: torch.Tensor,
    ) -> torch.Tensor:
        return F.cross_entropy(self(x, adj), y_cls)
