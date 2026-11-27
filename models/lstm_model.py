"""
LSTM / GRU / TemporalGCNClassifier for longitudinal substance-use prediction.

TemporalGCNClassifier
---------------------
At each wave t:
    spatial_t = GCN(A_t, x_t)       # peer-network encoding with SELF-LOOPS
    h_t       = GRU(spatial_t, h_{t-1})

``adj`` can be:
  - A single sparse torch.Tensor (N, N) — same graph used at every timestep
    (Task 1 GCN or a static T-GCN graph)
  - A list of T sparse torch.Tensors  — one graph per timestep (time-series
    graphs, used in Task 2 so that each wave's social environment is captured)

Self-loops are added during graph construction (in build_graphs.py /
abcd_loader.py) before row-normalization, so the GCN message-passing step
blends each node's own features with its neighbors' features.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Union


class _RNNBase(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, n_layers=2,
                 dropout=0.20, bidirectional=False, rnn_type="lstm"):
        super().__init__()
        self.hidden_dim    = hidden_dim
        self.n_layers      = n_layers
        self.bidirectional = bidirectional
        self.rnn_type      = rnn_type.lower()
        rnn_cls = nn.LSTM if self.rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_dim, hidden_size=hidden_dim, num_layers=n_layers,
            batch_first=True, dropout=dropout if n_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        dir_mul      = 2 if bidirectional else 1
        self.dropout = nn.Dropout(dropout)
        self.head    = nn.Linear(hidden_dim * dir_mul, 1)
        self._init_weights()

    def _init_weights(self):
        for name, p in self.rnn.named_parameters():
            if "weight_ih" in name:   nn.init.xavier_uniform_(p.data)
            elif "weight_hh" in name: nn.init.orthogonal_(p.data)
            elif "bias" in name:      nn.init.zeros_(p.data)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def encode(self, x):
        out, hidden = self.rnn(x)
        h = hidden[0] if self.rnn_type == "lstm" else hidden
        if self.bidirectional:
            h_last = torch.cat([h[-2], h[-1]], dim=-1)
        else:
            h_last = h[-1]
        return self.dropout(h_last)

    def forward(self, x):
        return self.head(self.encode(x)).squeeze(-1)

    def loss(self, x, y, pos_weight=None):
        return F.binary_cross_entropy_with_logits(
            self(x), y.float(), pos_weight=pos_weight)

    def predict_proba(self, x):
        with torch.no_grad():
            return torch.sigmoid(self(x))


class LSTMPredictor(_RNNBase):
    def __init__(self, input_dim, hidden_dim=128, n_layers=2,
                 dropout=0.20, bidirectional=False):
        super().__init__(input_dim, hidden_dim, n_layers, dropout, bidirectional, "lstm")


class GRUPredictor(_RNNBase):
    def __init__(self, input_dim, hidden_dim=128, n_layers=2,
                 dropout=0.20, bidirectional=False):
        super().__init__(input_dim, hidden_dim, n_layers, dropout, bidirectional, "gru")


# ---------------------------------------------------------------------------
# Temporal GCN for binary classification
# ---------------------------------------------------------------------------

class TemporalGCNClassifier(nn.Module):
    """
    T-GCN for binary classification.

    Parameters
    ----------
    input_dim    : F (number of features per node)
    hidden_dim   : GCN + GRU hidden size
    n_gcn_layers : number of GCN layers in the spatial encoder
    n_timesteps  : T (used for shape validation only; actual T from input)
    dropout      : dropout rate between GCN layers

    forward(x, adj)
    ---------------
    x   : (N, T, F)
    adj : single sparse (N, N) tensor  OR  list of T sparse (N, N) tensors
          — If a list, adj[t] is used at timestep t (time-varying graphs)
          — If a single tensor, the same graph is used at every timestep

    Returns logits (N,) from the final GRU hidden state.
    """

    def __init__(self, input_dim, hidden_dim=64, n_gcn_layers=2,
                 n_timesteps=6, dropout=0.10):
        super().__init__()
        from models.gnn import GCNLayer
        self.n_timesteps = n_timesteps
        self.hidden_dim  = hidden_dim

        dims = [input_dim] + [hidden_dim] * n_gcn_layers
        self.gcn_layers = nn.ModuleList([
            GCNLayer(dims[i], dims[i + 1]) for i in range(n_gcn_layers)
        ])
        self.dropout = nn.Dropout(dropout)
        self.gru     = nn.GRUCell(hidden_dim, hidden_dim)
        self.head    = nn.Linear(hidden_dim, 1)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _gcn(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = x
        for i, layer in enumerate(self.gcn_layers):
            h = layer(h, adj)
            if i < len(self.gcn_layers) - 1:
                h = self.dropout(h)
        return h

    def forward(
        self,
        x:   torch.Tensor,                            # (N, T, F)
        adj: Union[torch.Tensor, List[torch.Tensor]], # single or list[T]
    ) -> torch.Tensor:
        N, T, _ = x.shape
        h = torch.zeros(N, self.hidden_dim, device=x.device)
        for t in range(T):
            adj_t = adj[t] if isinstance(adj, list) else adj
            s = self._gcn(x[:, t, :], adj_t)
            h = self.gru(s, h)
        return self.head(h).squeeze(-1)   # (N,)

    def get_embeddings(
        self,
        x:   torch.Tensor,
        adj: Union[torch.Tensor, List[torch.Tensor]],
    ) -> torch.Tensor:
        """Return GRU hidden states → (N, T, hidden_dim)."""
        N, T, _ = x.shape
        h = torch.zeros(N, self.hidden_dim, device=x.device)
        hs = []
        for t in range(T):
            adj_t = adj[t] if isinstance(adj, list) else adj
            s = self._gcn(x[:, t, :], adj_t)
            h = self.gru(s, h)
            hs.append(h)
        return torch.stack(hs, dim=1)

    def loss(self, x, adj, y, pos_weight=None):
        return F.binary_cross_entropy_with_logits(
            self(x, adj), y.float(), pos_weight=pos_weight)

    def predict_proba(self, x, adj):
        with torch.no_grad():
            return torch.sigmoid(self(x, adj))
