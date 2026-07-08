
"""
MolMCL graph encoder (Multi‑channel learning for integrating structural hierarchies into
context‑dependent molecular representation).

This file is a *minimal* self-contained adaptation of the official MolMCL codebase:
- https://github.com/yuewan2/MolMCL

It provides:
- GINConv (edge-aware)
- GNN (GIN backbone)
- PromptAggr (prompt-guided aggregation)
- MolMCLGraphEncoder (multi-channel graph representation + prompt selection)

Designed to be used as a drop-in replacement for the original GIN branch in this repo,
without changing the rest of the training code.

Notes
-----
- For MolMCL pretrained checkpoints released by the authors, the default feature type is
  "super_rich": atom_feat_dim=170, bond_feat_dim=14 (GROVER/KANO-style features).
- This encoder expects PyG Data with attributes:
    x: [num_nodes, atom_feat_dim]
    edge_index: [2, num_edges]
    edge_attr: [num_edges, bond_feat_dim]
    batch: [num_nodes]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union, Any

import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import MessagePassing, global_mean_pool
    from torch_geometric.utils import add_self_loops, to_dense_batch
except Exception as e:
    raise ImportError(
        "MolMCLGraphEncoder requires torch_geometric. "
        "Please install PyTorch Geometric in your environment."
    ) from e


# -------------------------
# MolMCL components (GIN + prompt aggregation)
# -------------------------

# These constants are used only when atom_feat_dim / bond_feat_dim is None (basic features).
# We keep them to stay compatible with MolMCL checkpoints.
num_atom_type = 120
num_chirality_tag = 3

num_bond_type = 6  # including self-loop
num_bond_direction = 3


class GINConv(MessagePassing):
    """
    MolMCL's edge-aware GINConv.

    - Adds self-loops
    - Uses an edge embedding (either embedding tables for basic features, or a linear layer for rich features)
    - Message: x_j + edge_emb
    - Update: MLP(aggr_out)

    This is based on the official MolMCL implementation.
    """
    def __init__(self, emb_dim: int, aggr: str = "add", edge_feat_dim: Optional[int] = None):
        super().__init__(aggr=aggr)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.ReLU(),
            nn.Linear(2 * emb_dim, emb_dim),
        )
        self.edge_feat_dim = edge_feat_dim
        if edge_feat_dim is None:
            self.edge_embedding1 = nn.Embedding(num_bond_type, emb_dim)
            self.edge_embedding2 = nn.Embedding(num_bond_direction, emb_dim)
            torch.nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
            torch.nn.init.xavier_uniform_(self.edge_embedding2.weight.data)
        else:
            self.edge_embedding = nn.Linear(edge_feat_dim, emb_dim)
            torch.nn.init.xavier_uniform_(self.edge_embedding.weight.data)

    def _get_edge_embeddings(self, edge_attr: torch.Tensor) -> torch.Tensor:
        if self.edge_feat_dim is None:
            # edge_attr: [E, 2] (bond_type_idx, bond_dir_idx)
            return self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(edge_attr[:, 1])
        # edge_attr: [E, edge_feat_dim]
        return self.edge_embedding(edge_attr.float())

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Safety: make sure edge_attr exists
        if edge_attr is None:
            # create a dummy edge_attr so we can add self-loops
            if self.edge_feat_dim is None:
                edge_attr = torch.zeros((edge_index.size(1), 2), dtype=torch.long, device=edge_index.device)
            else:
                edge_attr = torch.zeros((edge_index.size(1), self.edge_feat_dim), dtype=torch.float, device=edge_index.device)

        # Add self-loops and corresponding attributes
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))

        if edge_attr.numel() == 0:
            # edgeless graph -> only self-loops
            if self.edge_feat_dim is None:
                self_loop_attr = torch.zeros((x.size(0), 2), dtype=torch.long, device=edge_index.device)
                self_loop_attr[:, 0] = 4  # self-loop bond type id in MolMCL
            else:
                self_loop_attr = torch.zeros((x.size(0), edge_attr.size(1)), dtype=edge_attr.dtype, device=edge_index.device)
                # MolMCL encodes self-loop by setting the first feature to 4 (as in the official code).
                if self_loop_attr.size(1) > 0:
                    self_loop_attr[:, 0] = 4
            edge_attr = self_loop_attr
        else:
            if self.edge_feat_dim is None:
                self_loop_attr = torch.zeros((x.size(0), 2), dtype=edge_attr.dtype, device=edge_index.device)
                self_loop_attr[:, 0] = 4
            else:
                self_loop_attr = torch.zeros((x.size(0), edge_attr.size(1)), dtype=edge_attr.dtype, device=edge_index.device)
                if self_loop_attr.size(1) > 0:
                    self_loop_attr[:, 0] = 4
            edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)

        edge_embeddings = self._get_edge_embeddings(edge_attr)
        return self.propagate(edge_index, x=x, edge_attr=edge_embeddings)

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return x_j + edge_attr

    def update(self, aggr_out: torch.Tensor) -> torch.Tensor:
        return self.mlp(aggr_out)


class GNN(nn.Module):
    """
    MolMCL's GIN backbone.

    Returns:
      - graph_representation: global mean pooled node representation (last layer, JK="last")
      - node_representation: node representation (last layer, JK="last")
    Optionally can return intermediate node representations (h_list).
    """
    def __init__(
        self,
        num_layer: int,
        emb_dim: int,
        JK: str = "last",
        drop_ratio: float = 0.0,
        atom_feat_dim: Optional[int] = None,
        bond_feat_dim: Optional[int] = None,
    ):
        super().__init__()
        self.num_layer = int(num_layer)
        self.drop_ratio = float(drop_ratio)
        self.JK = str(JK)
        self.name = "gin"

        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        # Node embedding
        if atom_feat_dim is None:
            self.basic_feat = True
            self.x_embedding1 = nn.Embedding(num_atom_type, emb_dim)
            self.x_embedding2 = nn.Embedding(num_chirality_tag, emb_dim)
            torch.nn.init.xavier_uniform_(self.x_embedding1.weight.data)
            torch.nn.init.xavier_uniform_(self.x_embedding2.weight.data)
        else:
            self.basic_feat = False
            self.x_embedding = nn.Linear(atom_feat_dim, emb_dim)
            torch.nn.init.xavier_uniform_(self.x_embedding.weight.data)

        # GNN layers
        self.gnns = nn.ModuleList([GINConv(emb_dim, aggr="add", edge_feat_dim=bond_feat_dim) for _ in range(self.num_layer)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(emb_dim) for _ in range(self.num_layer)])

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor],
        batch: torch.Tensor,
        return_h_list: bool = False,
    ):
        if self.basic_feat:
            x = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])
        else:
            x = self.x_embedding(x.float())

        h_list: List[torch.Tensor] = [x]
        for layer in range(self.num_layer):
            h = self.gnns[layer](h_list[layer], edge_index, edge_attr)
            h = self.batch_norms[layer](h)
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)
            h_list.append(h)

        if self.JK == "concat":
            node_representation = torch.cat(h_list, dim=1)
        elif self.JK == "last":
            node_representation = h_list[-1]
        elif self.JK == "max":
            hs = [h.unsqueeze(0) for h in h_list]
            node_representation = torch.max(torch.cat(hs, dim=0), dim=0)[0]
        elif self.JK == "sum":
            hs = [h.unsqueeze(0) for h in h_list]
            node_representation = torch.sum(torch.cat(hs[1:], dim=0), dim=0)
        else:
            raise NotImplementedError(f"Unsupported JK={self.JK}")

        graph_representation = global_mean_pool(node_representation, batch)

        if return_h_list:
            # return per-layer node states AFTER each GNN layer (exclude the initial embedding h_list[0])
            return graph_representation, node_representation, h_list[1:]
        return graph_representation, node_representation


class PromptAggr(nn.Module):
    """
    MolMCL prompt-guided aggregation module.

    Given dense node features (B, N, D) and node mask (B, N),
    returns:
      - h_g: (B, D) aggregated graph representation
      - h_x: (B, N, D) (optionally, post-attn node features; kept for compatibility)
      - score: attention map / score (for analysis)
    """
    def __init__(self, emb_dim: int, num_heads: int = 4, dropout: float = 0.0, layer_norm_out: bool = True):
        super().__init__()
        self.prompt_query = nn.Parameter(torch.randn(emb_dim))
        self.attn = nn.MultiheadAttention(emb_dim, num_heads, batch_first=True, dropout=dropout)
        self.linear = nn.Linear(emb_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)

        self.layer_norm_out = bool(layer_norm_out)
        if self.layer_norm_out:
            self.ln_out = nn.LayerNorm(emb_dim)

    def forward(
        self,
        batch_x: torch.Tensor,
        batch_mask: torch.Tensor,
        score_head_i: int = 0,
    ):
        # batch_x: (B, N, D)
        # batch_mask: (B, N) with True for valid nodes
        # key_padding_mask: True for padding positions
        if batch_mask.dtype != torch.bool:
            batch_mask = batch_mask.bool()
        key_padding_mask = ~batch_mask

        x = self.linear(batch_x)
        q = self.prompt_query.unsqueeze(0).unsqueeze(1).expand(batch_x.size(0), 1, -1)  # (B, 1, D)
        out, score = self.attn(q, x, x, key_padding_mask=key_padding_mask, need_weights=True)
        out = self.dropout(out)

        if self.layer_norm_out:
            out = self.ln_out(out)

        h_g = out.squeeze(1)  # (B, D)

        # score: (B, num_heads, 1, N) if average_attn_weights=False, but default average_attn_weights=True -> (B, 1, N)
        # We keep it as-is for compatibility.
        return h_g, x, score


class MolMCLGraphEncoder(nn.Module):
    """
    Graph encoder that mirrors MolMCL's finetune-time representation:

    - backbone encoder (GIN)
    - 3 prompt-guided aggregation heads (channels)
    - learnable prompt weights (softmax/temperature) to produce composite representation

    Output:
      - graph_rep: (B, emb_dim) composite
      - graph_reps: (3, B, emb_dim) per-channel
      - layer_graph_reps: list[(B, emb_dim)] per GNN layer (mean pool of per-layer node reps; optional)
      - layer_node_reps: list[(num_nodes, emb_dim)] per GNN layer (optional)
    """

    def __init__(
        self,
        num_layer: int = 5,
        emb_dim: int = 300,
        atom_feat_dim: Optional[int] = 170,
        bond_feat_dim: Optional[int] = 14,
        drop_ratio: float = 0.0,
        use_prompt: bool = True,
        aggr_head: int = 4,
        temperature: float = 0.5,
        act: str = "softmax",
        normalize: bool = False,
        layer_norm_out: bool = True,
    ):
        super().__init__()
        self.num_layer = int(num_layer)
        self.emb_dim = int(emb_dim)
        self.atom_feat_dim = atom_feat_dim
        self.bond_feat_dim = bond_feat_dim
        self.drop_ratio = float(drop_ratio)

        self.use_prompt = bool(use_prompt)
        self.temperature = float(temperature)
        self.act = str(act)
        self.normalize = bool(normalize)

        self.gnn = GNN(
            num_layer=self.num_layer,
            emb_dim=self.emb_dim,
            JK="last",
            drop_ratio=self.drop_ratio,
            atom_feat_dim=self.atom_feat_dim,
            bond_feat_dim=self.bond_feat_dim,
        )

        if self.use_prompt:
            # MolMCL uses 3 channels
            self.prompt_token = ["", "", ""]
            self.aggrs = nn.ModuleList(
                [PromptAggr(emb_dim=self.emb_dim, num_heads=aggr_head, dropout=self.drop_ratio, layer_norm_out=layer_norm_out)
                 for _ in range(len(self.prompt_token))]
            )
            self.prompt_weight = nn.Parameter(torch.FloatTensor(len(self.prompt_token)))
            # default init ~ normal like official code
            nn.init.normal_(self.prompt_weight)
        else:
            self.prompt_token = []
            self.aggrs = nn.ModuleList()
            self.prompt_weight = None

    @staticmethod
    def _torch_load_compat(path: str, map_location=None):
        try:
            return torch.load(path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=map_location)

    def load_pretrained(self, checkpoint_path: str, map_location=None, strict: bool = False):
        # Accept either a checkpoint file, or a directory that contains the released MolMCL checkpoints.
        if os.path.isdir(checkpoint_path):
            cands: List[str] = []
            for pat in ("*.pt", "*.pth", "*.bin"):
                cands.extend(glob.glob(os.path.join(checkpoint_path, pat)))
            if len(cands) == 0:
                raise FileNotFoundError(f"No checkpoint files found under directory: {checkpoint_path}")
            # Prefer files that match the backbone name (e.g. 'gin', 'gps') if possible.
            backbone_name = str(getattr(self.gnn, 'name', '')).lower()
            if backbone_name:
                preferred = [p for p in cands if backbone_name in os.path.basename(p).lower()]
                if preferred:
                    cands = preferred
            checkpoint_path = sorted(cands)[0]

        ckpt = self._torch_load_compat(checkpoint_path, map_location=map_location)
        # Official checkpoints often store state dict under key "wrapper"
        state = ckpt.get("wrapper", ckpt) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = self.load_state_dict(state, strict=strict)
        return missing, unexpected

    def freeze_aggr_module(self):
        for p in self.aggrs.parameters():
            p.requires_grad = False

    def get_prompt_weight(self, act: Optional[str] = None) -> torch.Tensor:
        if not self.use_prompt:
            raise RuntimeError("Prompt weights are unavailable because use_prompt=False")
        act = self.act if act is None else str(act)
        if act == "softmax":
            return F.softmax(self.prompt_weight / self.temperature, dim=-1)
        if act == "none":
            return self.prompt_weight
        raise NotImplementedError(f"Unknown act={act}")

    def encode(
        self,
        data,
        return_layer_reps: bool = True,
        return_node_reps: bool = False,
        return_scores: bool = False,
    ) -> Dict[str, Any]:
        # backbone
        if return_layer_reps or return_node_reps:
            h_g_last, node_rep, layer_node_reps = self.gnn(
                data.x, data.edge_index, getattr(data, "edge_attr", None), data.batch,
                return_h_list=True,
            )
        else:
            h_g_last, node_rep = self.gnn(
                data.x, data.edge_index, getattr(data, "edge_attr", None), data.batch,
                return_h_list=False,
            )
            layer_node_reps = None

        out: Dict[str, Any] = {}

        if not self.use_prompt:
            out["graph_rep"] = h_g_last
            out["graph_reps"] = None
            if return_layer_reps:
                out["layer_graph_reps"] = None
            if return_node_reps:
                out["layer_node_reps"] = None
            return out

        # prompt-guided aggregation on last-layer node reps (MolMCL finetune behavior)
        batch_x, batch_mask = to_dense_batch(node_rep, data.batch)  # (B, N, D) + (B, N)
        scores = []
        graph_reps = []
        score_head_i = -1 if return_scores else 0
        for aggr in self.aggrs:
            h_g, _, score = aggr(batch_x, batch_mask, score_head_i=score_head_i)
            if self.normalize:
                h_g = F.normalize(h_g, dim=-1)
            graph_reps.append(h_g)
            scores.append(score)

        graph_reps_stacked = torch.stack(graph_reps, dim=0)  # (3, B, D)
        prompt_weight = self.get_prompt_weight(act=self.act)  # (3,)
        graph_rep = torch.matmul(graph_reps_stacked.transpose(0, 2), prompt_weight).transpose(0, 1)  # (B, D)

        out["graph_rep"] = graph_rep
        out["graph_reps"] = graph_reps_stacked
        if return_scores:
            out["scores"] = scores

        if return_layer_reps and layer_node_reps is not None:
            # Mean-pool each layer's node reps to get a per-layer graph rep list
            layer_graph_reps: List[torch.Tensor] = [global_mean_pool(h, data.batch) for h in layer_node_reps]
            out["layer_graph_reps"] = layer_graph_reps
        if return_node_reps and layer_node_reps is not None:
            out["layer_node_reps"] = layer_node_reps

        return out
