# -*- coding: utf-8 -*-
"""
data_processing/loaddata_multitask.py (clean, robust)

Fixes:
- PyTorch 2.6+ torch.load defaults to weights_only=True, which breaks loading
  torch_geometric Data objects (e.g., DataEdgeAttr). We explicitly load with
  weights_only=False (with backward-compatible fallback).

Features:
- Loads processed_{dataset}/{dataset}_full_graphs.pt and text embeddings .pt
- Read fixed scaffold indices when specified in the configuration
- Optional speed path: attach per-graph text embedding as g.text_embed
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

try:
    from sklearn.model_selection import train_test_split  # type: ignore
except Exception:
    train_test_split = None


from data_processing.scaffold_split import FIXED_SCAFFOLD, split_options, split_and_record, record_partition


def _project_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _resolve_processed_dir(dataset: str, cfg: Dict[str, Any]) -> str:
    dataset = str(dataset).lower()

    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}
    hinted = data_cfg.get("processed_dir") or data_cfg.get("processed_data_dir") or cfg.get("processed_dir")

    cand_dirs: List[str] = []
    if hinted:
        hinted_abs = os.path.abspath(str(hinted))
        cand_dirs.extend([
            hinted_abs,
            os.path.join(hinted_abs, dataset),
            os.path.join(hinted_abs, f"processed_{dataset}"),
        ])

    root = _project_root()
    if cfg.get('data_root'):
        data_root = os.path.abspath(os.path.join(root, str(cfg['data_root'])))
        processed_dir = os.path.join(data_root, f'processed_{dataset}')
        if data_cfg.get('split_protocol') == FIXED_SCAFFOLD:
            if not os.path.isdir(processed_dir):
                raise FileNotFoundError(f'Missing {processed_dir}. Run scripts/prepare_splits.py --datasets {dataset} first.')
            return processed_dir
        cand_dirs.insert(0, processed_dir)
    cand_dirs.extend([
        os.path.join(root, "processed_data", dataset),
        os.path.join(root, "data", f"processed_{dataset}"),
        os.path.join(root, f"processed_{dataset}"),
        os.path.join(root, "data", "processed_data", dataset),
    ])

    for d in cand_dirs:
        if os.path.isdir(d):
            return d

    return cand_dirs[0]


def _pick_existing(paths: List[str]) -> str:
    for p in paths:
        if os.path.exists(p):
            return p
    return paths[0]


def _wants_token_text(cfg: Dict[str, Any] | None) -> bool:
    cfg = cfg or {}
    model_cfg = cfg.get("model_args", {}) if isinstance(cfg.get("model_args", {}), dict) else {}
    granularity = str(model_cfg.get("cross_attention_granularity", cfg.get("cross_attention_granularity", "pooled")) or "pooled")
    return granularity.strip().lower() in {"token", "tokens", "node", "nodes", "normal"}


def _resolve_text_embedding_path(processed_dir: str, dataset: str, text_model: str, token: bool = False) -> str:
    token_candidates = [
        os.path.join(processed_dir, f"{dataset}_full_text_token_embeddings_{text_model}.pt"),
        os.path.join(processed_dir, f"{dataset}_text_token_embeddings_{text_model}.pt"),
        os.path.join(processed_dir, "full_text_token_embeddings.pt"),
        os.path.join(processed_dir, "text_token_embeddings.pt"),
        os.path.join(processed_dir, f"{dataset}_full_token_embeddings_{text_model}.pt"),
    ]
    pooled_candidates = [
        os.path.join(processed_dir, f"{dataset}_full_text_embeddings_{text_model}.pt"),
        os.path.join(processed_dir, f"{dataset}_text_embeddings_{text_model}.pt"),
        os.path.join(processed_dir, "full_text_embeddings.pt"),
        os.path.join(processed_dir, "text_embeddings.pt"),
    ]
    return _pick_existing((token_candidates + pooled_candidates) if token else pooled_candidates)


def _load_text_embeddings(processed_dir: str, dataset: str, text_model: str, token: bool = False) -> torch.Tensor:
    text_model = str(text_model).lower()
    combo_map = {
        "qwen_bert": ["qwen", "bert"],
        "bert_qwen": ["bert", "qwen"],
        "qwen+bert": ["qwen", "bert"],
        "bert+qwen": ["bert", "qwen"],
        "qwen_scibert": ["qwen", "scibert"],
        "scibert_qwen": ["scibert", "qwen"],
        "qwen+scibert": ["qwen", "scibert"],
        "scibert+qwen": ["scibert", "qwen"],
    }
    if text_model in combo_map:
        if token:
            raise RuntimeError("Token-level text embeddings are not supported for combined text_model values.")
        tensors = []
        paths = []
        for part in combo_map[text_model]:
            path = _resolve_text_embedding_path(processed_dir, dataset, part)
            if not os.path.exists(path):
                raise FileNotFoundError(f"Text embeddings file not found: {path}")
            tensor = _torch_load_any(path)
            if not torch.is_tensor(tensor) or tensor.dim() != 2:
                raise RuntimeError(f"Invalid text embedding tensor: {path}")
            tensors.append(tensor.float())
            paths.append(path)
        rows = {int(t.shape[0]) for t in tensors}
        if len(rows) != 1:
            raise RuntimeError(f"Text embedding row mismatch for {text_model}: {[tuple(t.shape) for t in tensors]}")
        print(f"[INFO] Combined text embeddings: {text_model} dims={[int(t.shape[1]) for t in tensors]}")
        return torch.cat(tensors, dim=1)

    text_path = _resolve_text_embedding_path(processed_dir, dataset, text_model, token=token)
    if not os.path.exists(text_path):
        raise FileNotFoundError(f"Text embeddings file not found: {text_path}")
    text_emb = _torch_load_any(text_path)
    valid_dims = {2, 3} if token else {2}
    if not torch.is_tensor(text_emb) or text_emb.dim() not in valid_dims:
        raise RuntimeError(f"Invalid text embedding tensor: {text_path}")
    return text_emb



def _resolve_graph_feat_type(cfg: Dict[str, Any]) -> str:
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}
    explicit = data_cfg.get("graph_feat_type", cfg.get("graph_feat_type", None))
    if explicit:
        return str(explicit).lower().strip()
    model_cfg = cfg.get("model_args", {}) if isinstance(cfg.get("model_args", {}), dict) else {}
    gnn_type = str(model_cfg.get("gnn_type") or cfg.get("gnn_type") or "molmcl").lower()
    return "molmcl_super_rich" if gnn_type == "molmcl" else "simple"

def _torch_load_any(path: str):
    # PyTorch 2.6+: default weights_only=True; explicitly disable for Data objects.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        # older torch without weights_only
        return torch.load(path, map_location="cpu")


def _ensure_graph_ids(graphs: List[Data]) -> None:
    for i, g in enumerate(graphs):
        if not hasattr(g, "graph_id") or getattr(g, "graph_id") is None:
            g.graph_id = torch.tensor(i, dtype=torch.long)
        else:
            gid = getattr(g, "graph_id")
            if torch.is_tensor(gid):
                g.graph_id = gid.long().view(())
            else:
                g.graph_id = torch.tensor(int(gid), dtype=torch.long)


def _fix_multitask_y_inplace(graphs: List[Data]) -> None:
    for g in graphs:
        y = getattr(g, "y", None)
        if y is None:
            continue
        if not torch.is_tensor(y):
            y = torch.tensor(y, dtype=torch.float32)
        y = y.float()
        if y.dim() == 0:
            y = y.view(1)
        elif y.dim() > 1:
            y = y.view(-1)
        g.y = y


def _build_stratify_key(y_mat: np.ndarray) -> np.ndarray:
    known = (y_mat != -1).astype(np.int32)
    pos = (y_mat == 1).astype(np.int32)
    known_cnt = known.sum(axis=1)
    pos_cnt = pos.sum(axis=1)
    key = np.stack([pos_cnt, known_cnt], axis=1)
    return np.array([f"{a}_{b}" for a, b in key], dtype=object)


def _iterative_multilabel_split(n: int, seed: int, y_multilabel: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy iterative split for sparse multilabel datasets.

    The proxy count split used by the original loader can leave rare labels with no
    validation positives. This split first reserves positive examples for each task in
    train/valid/test, then fills the remaining capacity randomly.
    """
    rng = np.random.RandomState(seed)
    idx_all = np.arange(n, dtype=np.int64)
    y_pos = (np.asarray(y_multilabel) == 1)
    if y_pos.ndim != 2 or y_pos.shape[0] != n:
        raise ValueError("Invalid multilabel matrix for iterative split")

    n_train = int(round(0.8 * n))
    n_valid = int(round(0.1 * n))
    n_test = n - n_train - n_valid
    target_sizes = np.asarray([n_train, n_valid, n_test], dtype=np.int64)

    pos_counts = y_pos.sum(axis=0).astype(np.int64)
    desired_pos = np.zeros((3, y_pos.shape[1]), dtype=np.int64)
    for task, total in enumerate(pos_counts):
        total = int(total)
        if total <= 0:
            continue
        valid_need = int(round(total * 0.1))
        test_need = int(round(total * 0.1))
        if total >= 3:
            valid_need = max(1, valid_need)
            test_need = max(1, test_need)
        if valid_need + test_need >= total:
            valid_need = 1 if total >= 2 else 0
            test_need = 1 if total >= 3 else 0
        train_need = max(0, total - valid_need - test_need)
        desired_pos[:, task] = [train_need, valid_need, test_need]

    assignment = np.full(n, -1, dtype=np.int8)
    split_sizes = np.zeros(3, dtype=np.int64)
    split_pos = np.zeros_like(desired_pos)

    def _assign(sample_idx: int, split_id: int) -> bool:
        if assignment[sample_idx] >= 0 or split_sizes[split_id] >= target_sizes[split_id]:
            return False
        assignment[sample_idx] = split_id
        split_sizes[split_id] += 1
        split_pos[split_id] += y_pos[sample_idx].astype(np.int64)
        return True

    # Rare tasks are placed first, prioritizing validation/test positives because these
    # are the bottleneck for a meaningful validation ROC-AUC.
    task_order = [int(t) for t in np.argsort(np.where(pos_counts > 0, pos_counts, np.iinfo(np.int64).max))]
    for task in task_order:
        if pos_counts[task] <= 0:
            continue
        for split_id in (1, 2, 0):
            while split_pos[split_id, task] < desired_pos[split_id, task]:
                candidates = np.where((assignment < 0) & y_pos[:, task])[0]
                if candidates.size == 0:
                    break
                rng.shuffle(candidates)
                need = np.maximum(0, desired_pos[split_id] - split_pos[split_id])
                scores = y_pos[candidates].astype(np.int64).dot(need)
                capacity_ratio = (target_sizes[split_id] - split_sizes[split_id]) / max(1, target_sizes[split_id])
                best = int(candidates[int(np.argmax(scores + 1e-6 * capacity_ratio))])
                if not _assign(best, split_id):
                    break

    # Assign remaining positive samples to the split whose still-unsatisfied task needs
    # benefit most from that sample.
    positive_samples = np.where((assignment < 0) & (y_pos.sum(axis=1) > 0))[0]
    rng.shuffle(positive_samples)
    for sample_idx in positive_samples:
        available = [s for s in range(3) if split_sizes[s] < target_sizes[s]]
        if not available:
            break
        scores = []
        for split_id in available:
            need = np.maximum(0, desired_pos[split_id] - split_pos[split_id])
            size_need = (target_sizes[split_id] - split_sizes[split_id]) / max(1, target_sizes[split_id])
            scores.append(float(y_pos[sample_idx].astype(np.int64).dot(need)) + 0.01 * size_need)
        _assign(int(sample_idx), int(available[int(np.argmax(scores))]))

    remaining = np.where(assignment < 0)[0]
    rng.shuffle(remaining)
    cursor = 0
    for split_id in range(3):
        need = int(target_sizes[split_id] - split_sizes[split_id])
        if need <= 0:
            continue
        take = remaining[cursor:cursor + need]
        assignment[take] = split_id
        cursor += need

    if np.any(assignment < 0):
        leftover = np.where(assignment < 0)[0]
        for sample_idx in leftover:
            split_id = int(np.argmin(split_sizes / np.maximum(1, target_sizes)))
            _assign(int(sample_idx), split_id)

    train_idx = idx_all[assignment == 0]
    valid_idx = idx_all[assignment == 1]
    test_idx = idx_all[assignment == 2]
    rng.shuffle(train_idx)
    rng.shuffle(valid_idx)
    rng.shuffle(test_idx)
    return train_idx, valid_idx, test_idx


def _split_indices(
    n: int,
    seed: int,
    y_multilabel: np.ndarray | None,
    split_strategy: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split into train/valid/test using 80/10/10.

    For multilabel data, ``auto`` defaults to the project iterative multilabel split so
    rare labels are represented in validation/test when possible. Explicit proxy-style
    strategies still use the older positive/known-count stratification path.
    """
    rng = np.random.RandomState(seed)
    idx_all = np.arange(n, dtype=np.int64)

    def _random_split():
        rng.shuffle(idx_all)
        n_train = int(round(0.8 * n))
        n_valid = int(round(0.1 * n))
        train_idx = idx_all[:n_train]
        valid_idx = idx_all[n_train:n_train + n_valid]
        test_idx = idx_all[n_train + n_valid:]
        return train_idx, valid_idx, test_idx

    strategy = str(split_strategy or "auto").strip().lower()

    if y_multilabel is not None and strategy in {"auto", "multilabel_iterative", "iterative_multilabel"}:
        try:
            return _iterative_multilabel_split(n, seed, y_multilabel)
        except Exception:
            return _random_split()

    if strategy in {"random", "random_split", "shuffle"} or y_multilabel is None or train_test_split is None:
        return _random_split()

    key_all = _build_stratify_key(y_multilabel)

    try:
        # 80/20 first
        train_idx, temp_idx = train_test_split(
            idx_all,
            test_size=0.2,
            random_state=seed,
            shuffle=True,
            stratify=key_all,
        )
        # split 20 into 10/10
        key_temp = key_all[temp_idx]
        valid_idx, test_idx = train_test_split(
            temp_idx,
            test_size=0.5,
            random_state=seed,
            shuffle=True,
            stratify=key_temp,
        )
        return np.asarray(train_idx), np.asarray(valid_idx), np.asarray(test_idx)
    except ValueError:
        # e.g. "least populated class has only 1 member"
        return _random_split()
def load_data(
    dataset_name: str,
    batch_size: int,
    device: torch.device,
    cfg: Dict[str, Any],
    text_model_type: str,
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    dataset = str(dataset_name).lower()
    text_model = str(text_model_type).lower()

    processed_dir = _resolve_processed_dir(dataset, cfg)

    graph_feat_type = _resolve_graph_feat_type(cfg)
    graphs_path = _pick_existing([
        os.path.join(processed_dir, f"{dataset}_full_graphs_{graph_feat_type}.pt"),
        os.path.join(processed_dir, f"{dataset}_full_graphs.pt"),
        os.path.join(processed_dir, f"{dataset}_graphs.pt"),
        os.path.join(processed_dir, "full_graphs.pt"),
        os.path.join(processed_dir, "graphs.pt"),
    ])

    if not os.path.exists(graphs_path):
        raise FileNotFoundError(f"Graphs file not found: {graphs_path}")

    graphs: List[Data] = _torch_load_any(graphs_path)
    wants_token_text = _wants_token_text(cfg)
    text_emb: torch.Tensor = _load_text_embeddings(processed_dir, dataset, text_model, token=wants_token_text)

    if not isinstance(graphs, list) or len(graphs) == 0:
        raise RuntimeError(f"Invalid graphs loaded from: {graphs_path}")

    n_graphs = len(graphs)
    if int(text_emb.shape[0]) != int(n_graphs):
        raise RuntimeError(
            f"Graph/Text size mismatch: graphs={n_graphs} vs text_emb={int(text_emb.shape[0])}\n"
            f"graphs_path={graphs_path}\ntext_model={text_model}"
        )

    split_strategy, seed = split_options(cfg)
    scaffold_parts = split_and_record(graphs, dataset, processed_dir, cfg) if split_strategy == "scaffold" else None
    _ensure_graph_ids(graphs)
    _fix_multitask_y_inplace(graphs)

    # y_mat for best-effort stratification
    y_mat = None
    try:
        y_list = []
        for g in graphs:
            y = getattr(g, "y", None)
            if y is None:
                y_list = None
                break
            y_list.append(y.detach().cpu().numpy().reshape(-1))
        if y_list is not None and len(y_list) == n_graphs:
            y_mat = np.stack(y_list, axis=0)
    except Exception:
        y_mat = None

    if scaffold_parts is not None:
        train_idx, valid_idx, test_idx = scaffold_parts
    else:
        train_idx, valid_idx, test_idx = _split_indices(
            n_graphs, seed=seed, y_multilabel=y_mat, split_strategy=split_strategy)
        record_partition(graphs, dataset, processed_dir, cfg, (train_idx, valid_idx, test_idx))

    # Attach the matching text embedding to each graph.
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}
    attach_text_embed = bool(data_cfg.get("attach_text_embed", True))
    if attach_text_embed:
        for i, g in enumerate(graphs):
            g.text_embed = text_emb[i].unsqueeze(0)  # [1, D] so Batch concatenates to [B, D]

    train_graphs = [graphs[i] for i in train_idx]
    valid_graphs = [graphs[i] for i in valid_idx]
    test_graphs = [graphs[i] for i in test_idx]

    num_workers = int(data_cfg.get("num_workers", 0))
    pin_memory = bool(data_cfg.get("pin_memory", device.type == "cuda"))
    persistent_workers = bool(data_cfg.get("persistent_workers", (num_workers > 0)))

    train_loader = DataLoader(
        train_graphs, batch_size=int(batch_size), shuffle=True, drop_last=False,
        num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers
    )
    valid_loader = DataLoader(
        valid_graphs, batch_size=int(batch_size), shuffle=False, drop_last=False,
        num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers
    )
    test_loader = DataLoader(
        test_graphs, batch_size=int(batch_size), shuffle=False, drop_last=False,
        num_workers=num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers
    )

    g0 = train_graphs[0]
    if not hasattr(g0, "x") or g0.x is None:
        raise RuntimeError("Graph missing node feature x")
    gnn_input_dim = int(g0.x.shape[-1])
    text_input_dim = int(text_emb.shape[-1])

    # keep legacy signature: loaders + (same) text tensors + dims
    return (
        train_loader, valid_loader, test_loader,
        text_emb, text_emb, text_emb,
        gnn_input_dim, text_input_dim
    )
