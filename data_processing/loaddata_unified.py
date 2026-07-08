#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""data_processing/loaddata.py (unified)

这个版本把 **单任务分类 / 多分类 / 回归** 的 runtime split 逻辑统一起来：

- classification (binary)：继续使用“重试 stratified split，确保 valid/test 都含 0/1”，避免 AUC=None
- classification (multiclass)：一次 stratified split（不强制每个类都出现）
- regression：random stratified split（对连续 y 做分位数分箱后 stratify；不把 y 强转成 int）

同时保留：
- 如果存在 aligned_* 文件就优先使用（保证可复现）
- 每个 split 打印合理的统计信息

覆盖到你的项目：
  <项目根目录>/data_processing/loaddata.py
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split


def _project_root() -> str:
    this_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(this_dir, ".."))


def torch_load_compat(path: str, map_location=None):
    """兼容 torch<2.0 没有 weights_only 参数的情况。"""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _get_task_type(config: dict) -> str:
    m = (config or {}).get("model_args", {}) or {}
    return str((config or {}).get("task_type") or m.get("task_type") or "classification").lower()


def _resolve_graph_feat_type(config: dict | None) -> str:
    cfg = config or {}
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data", {}), dict) else {}
    explicit = data_cfg.get("graph_feat_type", cfg.get("graph_feat_type", None))
    if explicit:
        return str(explicit).lower().strip()
    m = cfg.get("model_args", {}) if isinstance(cfg.get("model_args", {}), dict) else {}
    gnn_type = str(m.get("gnn_type") or cfg.get("gnn_type") or "molmcl").lower()
    return "molmcl_super_rich" if gnn_type == "molmcl" else "simple"


def _attach_text_embed(graphs: List, embeds: torch.Tensor):
    for i, g in enumerate(graphs):
        te = embeds[i]
        if isinstance(te, torch.Tensor) and te.dim() == 1:
            te = te.unsqueeze(0)
        elif isinstance(te, torch.Tensor) and te.dim() == 2:
            te = te.unsqueeze(0)
        g.text_embed = te


def _wants_token_text(config: dict | None) -> bool:
    cfg = config or {}
    m = cfg.get("model_args", {}) if isinstance(cfg.get("model_args", {}), dict) else {}
    granularity = str(m.get("cross_attention_granularity", cfg.get("cross_attention_granularity", "pooled")) or "pooled")
    return granularity.strip().lower() in {"token", "tokens", "node", "nodes", "normal"}


def _text_embedding_candidates(processed_dir: str, dataset: str, text_model: str, token: bool = False) -> List[str]:
    if token:
        return [
            os.path.join(processed_dir, f"{dataset}_full_text_token_embeddings_{text_model}.pt"),
            os.path.join(processed_dir, f"{dataset}_text_token_embeddings_{text_model}.pt"),
            os.path.join(processed_dir, "full_text_token_embeddings.pt"),
            os.path.join(processed_dir, "text_token_embeddings.pt"),
            os.path.join(processed_dir, f"{dataset}_full_token_embeddings_{text_model}.pt"),
        ] + _text_embedding_candidates(processed_dir, dataset, text_model, token=False)
    return [
        os.path.join(processed_dir, f"{dataset}_full_text_embeddings_{text_model}.pt"),
        os.path.join(processed_dir, f"{dataset}_text_embeddings_{text_model}.pt"),
        os.path.join(processed_dir, "full_text_embeddings.pt"),
        os.path.join(processed_dir, "text_embeddings.pt"),
    ]


def _extract_labels_int(graphs: List) -> Optional[np.ndarray]:
    labels = []
    for g in graphs:
        y = getattr(g, "y", None)
        if y is None:
            return None
        try:
            labels.append(int(y.view(-1)[0].item()))
        except Exception:
            return None
    return np.array(labels, dtype=int)


def _extract_targets_float(graphs: List) -> Optional[np.ndarray]:
    ys = []
    for g in graphs:
        y = getattr(g, "y", None)
        if y is None:
            return None
        try:
            ys.append(float(y.view(-1)[0].item()))
        except Exception:
            return None
    return np.array(ys, dtype=float)


def _print_label_dist(name: str, labels: np.ndarray):
    uniq, cnt = np.unique(labels.astype(int), return_counts=True)
    print(f"[INFO] {name} label distribution: {dict(zip(uniq.tolist(), cnt.tolist()))}")


def _print_reg_stats(name: str, y: np.ndarray):
    if y.size == 0:
        print(f"[INFO] {name} y stats: empty")
        return
    print(
        f"[INFO] {name} y stats: n={int(y.size)}, min={float(np.min(y)):.4f}, max={float(np.max(y)):.4f}, "
        f"mean={float(np.mean(y)):.4f}, std={float(np.std(y)):.4f}"
    )




def _make_regression_strata(y: np.ndarray, max_bins: int = 10, min_bins: int = 2) -> np.ndarray | None:
    """Create stratification labels for regression by binning targets.

    Paper reports "random stratified split" for regression benchmarks.
    Since y is continuous, we approximate stratification by quantile bins.

    We try decreasing number of bins until sklearn's stratified split is feasible.
    Returns integer labels in [0, n_bins-1] or None if binning fails.
    """
    if y is None or y.size < 10:
        return None

    y = y.astype(float)
    n = int(y.size)
    # Start from a conservative bin count; too many bins can create tiny strata.
    start_bins = int(max( min(max_bins, max(min_bins, n // 50)), min_bins))
    # Ensure at least min_bins
    start_bins = max(start_bins, min_bins)

    for n_bins in range(start_bins, min_bins - 1, -1):
        try:
            # Quantile edges; remove duplicates to avoid empty/zero-width bins
            edges = np.quantile(y, np.linspace(0.0, 1.0, n_bins + 1))
            edges = np.unique(edges)
            if edges.size < 3:
                continue
            # Digitize into bins
            labels = np.digitize(y, edges[1:-1], right=True)
            # Check each bin has enough samples to support two-stage 80/10/10 split
            _, counts = np.unique(labels, return_counts=True)
            if counts.min() < 3:
                continue
            return labels.astype(int)
        except Exception:
            continue
    return None
def _runtime_split_binary_retry(graphs: List, embeds: torch.Tensor, max_tries: int = 50):
    labels = _extract_labels_int(graphs)
    idx = np.arange(len(graphs))
    if labels is None:
        tr, tmp = train_test_split(idx, test_size=0.2, random_state=42)
        va, te = train_test_split(tmp, test_size=0.5, random_state=42)
        return (
            [graphs[i] for i in tr], [graphs[i] for i in va], [graphs[i] for i in te],
            embeds[tr], embeds[va], embeds[te],
        )

    for rs in range(42, 42 + max_tries):
        tr, tmp = train_test_split(idx, test_size=0.2, random_state=rs, stratify=labels)
        tmp_labels = labels[tmp]
        va, te = train_test_split(tmp, test_size=0.5, random_state=rs, stratify=tmp_labels)
        va_labels = labels[va]
        te_labels = labels[te]
        if len(np.unique(va_labels)) >= 2 and len(np.unique(te_labels)) >= 2:
            _print_label_dist("Train", labels[tr])
            _print_label_dist("Valid", va_labels)
            _print_label_dist("Test", te_labels)
            print(f"[INFO] Runtime random stratified split OK with random_state={rs}")
            return (
                [graphs[i] for i in tr], [graphs[i] for i in va], [graphs[i] for i in te],
                embeds[tr], embeds[va], embeds[te],
            )

    print("[WARN] Could not find a split where both valid/test contain both classes. Using last attempt.")
    return (
        [graphs[i] for i in tr], [graphs[i] for i in va], [graphs[i] for i in te],
        embeds[tr], embeds[va], embeds[te],
    )


def _runtime_split_multiclass(graphs: List, embeds: torch.Tensor):
    labels = _extract_labels_int(graphs)
    idx = np.arange(len(graphs))
    if labels is None:
        tr, tmp = train_test_split(idx, test_size=0.2, random_state=42)
        va, te = train_test_split(tmp, test_size=0.5, random_state=42)
    else:
        try:
            tr, tmp = train_test_split(idx, test_size=0.2, random_state=42, stratify=labels)
            va, te = train_test_split(tmp, test_size=0.5, random_state=42, stratify=labels[tmp])
        except Exception:
            tr, tmp = train_test_split(idx, test_size=0.2, random_state=42)
            va, te = train_test_split(tmp, test_size=0.5, random_state=42)

    if labels is not None:
        _print_label_dist("Train", labels[tr])
        _print_label_dist("Valid", labels[va])
        _print_label_dist("Test", labels[te])
        print("[INFO] Runtime random stratified split (multiclass, 80/10/10) done with random_state=42")

    return (
        [graphs[i] for i in tr], [graphs[i] for i in va], [graphs[i] for i in te],
        embeds[tr], embeds[va], embeds[te],
    )



def _runtime_split_regression(graphs: List, embeds: torch.Tensor, config: dict | None = None):
    """80/10/10 random split for regression (paper-style by default).

    When config explicitly sets split_strategy=stratified, quantile-binned stratification
    is used as a best-effort approximation for continuous targets.
    """
    idx = np.arange(len(graphs))
    y = _extract_targets_float(graphs)

    cfg = config or {}
    data_cfg = cfg.get('data', {}) if isinstance(cfg.get('data', {}), dict) else {}
    strategy = str(data_cfg.get('split_strategy', cfg.get('split_strategy', 'auto'))).strip().lower()
    bins = int(cfg.get('regression_stratify_bins', 10))

    use_stratify = (strategy == 'stratified') and (y is not None)
    strata = _make_regression_strata(y, max_bins=bins) if use_stratify else None

    try:
        if strata is not None:
            tr, tmp = train_test_split(idx, test_size=0.2, random_state=42, stratify=strata)
            strata_tmp = strata[tmp]
            va, te = train_test_split(tmp, test_size=0.5, random_state=42, stratify=strata_tmp)
            split_type = 'stratified (regression; binned)'
        else:
            tr, tmp = train_test_split(idx, test_size=0.2, random_state=42)
            va, te = train_test_split(tmp, test_size=0.5, random_state=42)
            split_type = 'random (paper-style 80/10/10)'
    except Exception:
        tr, tmp = train_test_split(idx, test_size=0.2, random_state=42)
        va, te = train_test_split(tmp, test_size=0.5, random_state=42)
        split_type = 'random (paper-style 80/10/10; fallback)'

    if y is not None:
        _print_reg_stats('Train', y[tr])
        _print_reg_stats('Valid', y[va])
        _print_reg_stats('Test', y[te])
        print(f"[INFO] Runtime {split_type} split done with random_state=42")

    return (
        [graphs[i] for i in tr], [graphs[i] for i in va], [graphs[i] for i in te],
        embeds[tr], embeds[va], embeds[te],
    )


def load_data(dataset_name: str, batch_size: int, device: torch.device, config: dict, text_model_type: str):
    dataset_name = str(dataset_name).lower()
    text_model_type = str(text_model_type).lower()

    project_root = _project_root()
    data_root = config.get("data_root", None)
    if not data_root:
        data_root = os.path.join(project_root, "data")
    else:
        data_root = os.path.abspath(os.path.expanduser(str(data_root)))

    processed_dir = os.path.join(data_root, f"processed_{dataset_name}")
    wants_token_text = _wants_token_text(config)

    # prefer aligned if exists
    graph_feat_type = _resolve_graph_feat_type(config)
    train_g = os.path.join(processed_dir, f"aligned_{dataset_name}_train_graphs_{graph_feat_type}.pt")
    valid_g = os.path.join(processed_dir, f"aligned_{dataset_name}_valid_graphs_{graph_feat_type}.pt")
    test_g = os.path.join(processed_dir, f"aligned_{dataset_name}_test_graphs_{graph_feat_type}.pt")
    if not all(os.path.exists(p) for p in [train_g, valid_g, test_g]):
        train_g = os.path.join(processed_dir, f"aligned_{dataset_name}_train_graphs.pt")
        valid_g = os.path.join(processed_dir, f"aligned_{dataset_name}_valid_graphs.pt")
        test_g = os.path.join(processed_dir, f"aligned_{dataset_name}_test_graphs.pt")
    if wants_token_text:
        train_e = os.path.join(processed_dir, f"aligned_{dataset_name}_train_text_token_embeddings_{text_model_type}.pt")
        valid_e = os.path.join(processed_dir, f"aligned_{dataset_name}_valid_text_token_embeddings_{text_model_type}.pt")
        test_e = os.path.join(processed_dir, f"aligned_{dataset_name}_test_text_token_embeddings_{text_model_type}.pt")
        if not all(os.path.exists(p) for p in [train_e, valid_e, test_e]):
            train_e = os.path.join(processed_dir, f"aligned_{dataset_name}_train_text_embeddings_{text_model_type}.pt")
            valid_e = os.path.join(processed_dir, f"aligned_{dataset_name}_valid_text_embeddings_{text_model_type}.pt")
            test_e = os.path.join(processed_dir, f"aligned_{dataset_name}_test_text_embeddings_{text_model_type}.pt")
    else:
        train_e = os.path.join(processed_dir, f"aligned_{dataset_name}_train_text_embeddings_{text_model_type}.pt")
        valid_e = os.path.join(processed_dir, f"aligned_{dataset_name}_valid_text_embeddings_{text_model_type}.pt")
        test_e = os.path.join(processed_dir, f"aligned_{dataset_name}_test_text_embeddings_{text_model_type}.pt")

    if all(os.path.exists(p) for p in [train_g, valid_g, test_g, train_e, valid_e, test_e]):
        print(f"[INFO] Using ALIGNED split dataset: {processed_dir}")
        train_graphs = torch_load_compat(train_g, map_location=device)
        valid_graphs = torch_load_compat(valid_g, map_location=device)
        test_graphs = torch_load_compat(test_g, map_location=device)
        embed_device = "cpu" if wants_token_text else device
        train_embeds = torch_load_compat(train_e, map_location=embed_device)
        valid_embeds = torch_load_compat(valid_e, map_location=embed_device)
        test_embeds = torch_load_compat(test_e, map_location=embed_device)
    else:
        full_graphs_path = os.path.join(processed_dir, f"{dataset_name}_full_graphs_{graph_feat_type}.pt")
        if not os.path.exists(full_graphs_path):
            full_graphs_path = os.path.join(processed_dir, f"{dataset_name}_full_graphs.pt")
        full_embeds_path = None
        for cand in _text_embedding_candidates(processed_dir, dataset_name, text_model_type, token=wants_token_text):
            if os.path.exists(cand):
                full_embeds_path = cand
                break
        if full_embeds_path is None:
            full_embeds_path = _text_embedding_candidates(processed_dir, dataset_name, text_model_type, token=wants_token_text)[0]
        if not (os.path.exists(full_graphs_path) and os.path.exists(full_embeds_path)):
            raise FileNotFoundError(f"Missing processed files in {processed_dir}")

        print(f"[INFO] Using FULL dataset + runtime split: {processed_dir}")
        graphs = torch_load_compat(full_graphs_path, map_location=device)
        embed_device = "cpu" if wants_token_text else device
        embeds = torch_load_compat(full_embeds_path, map_location=embed_device)

        task_type = _get_task_type(config)
        if task_type == "regression":
            train_graphs, valid_graphs, test_graphs, train_embeds, valid_embeds, test_embeds = _runtime_split_regression(graphs, embeds, config)
        else:
            labels = _extract_labels_int(graphs)
            is_binary = False
            if labels is not None:
                uniq = np.unique(labels)
                is_binary = (uniq.size <= 2) and set(uniq.tolist()).issubset({0, 1})
            if is_binary:
                train_graphs, valid_graphs, test_graphs, train_embeds, valid_embeds, test_embeds = _runtime_split_binary_retry(graphs, embeds)
            else:
                train_graphs, valid_graphs, test_graphs, train_embeds, valid_embeds, test_embeds = _runtime_split_multiclass(graphs, embeds)

    _attach_text_embed(train_graphs, train_embeds)
    _attach_text_embed(valid_graphs, valid_embeds)
    _attach_text_embed(test_graphs, test_embeds)

    train_cfg = config.get("train", {}) or {} if isinstance(config, dict) else {}
    if isinstance(config, dict) and "drop_last" in config:
        drop_last = bool(config.get("drop_last"))
    elif isinstance(train_cfg, dict) and "drop_last" in train_cfg:
        drop_last = bool(train_cfg.get("drop_last"))
    else:
        drop_last = True

    train_loader = DataLoader(train_graphs, batch_size=int(batch_size), shuffle=True, drop_last=drop_last)
    valid_loader = DataLoader(valid_graphs, batch_size=int(batch_size), shuffle=False)
    test_loader = DataLoader(test_graphs, batch_size=int(batch_size), shuffle=False)

    gnn_input_dim = int(train_graphs[0].x.shape[1])
    text_input_dim = int(train_embeds.shape[-1])

    return (
        train_loader,
        valid_loader,
        test_loader,
        train_embeds,
        valid_embeds,
        test_embeds,
        gnn_input_dim,
        text_input_dim,
    )
