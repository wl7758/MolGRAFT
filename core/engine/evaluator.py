#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
core.engine.evaluator

Supports:
- classification (single-task) : CrossEntropyLoss + accuracy + AUC
- multitask classification     : masked BCE + per-task AUC + averaged AUC
- regression                   : MSE

Notes:
- For multitask, missing labels must be encoded as -1 or NaN.
- AUC is computed per task on samples where labels are present AND both classes exist,
  then averaged across valid tasks (paper-style "average AUC").
"""

from __future__ import annotations

from typing import Optional, Tuple, Dict, Any, Union, List

import numpy as np
import torch
import torch.nn as nn

try:
    from sklearn.metrics import roc_auc_score, confusion_matrix
except Exception:
    roc_auc_score = None
    confusion_matrix = None

import matplotlib.pyplot as plt


def _reshape_pyg_batched_text(text_embed: torch.Tensor, batch_num_graphs: Optional[int]) -> torch.Tensor:
    if text_embed is None:
        return text_embed
    if not isinstance(text_embed, torch.Tensor):
        return text_embed
    if text_embed.dim() == 3 and text_embed.shape[1] == 1:
        return text_embed.squeeze(1)
    if text_embed.dim() == 2:
        return text_embed
    if text_embed.dim() == 1 and batch_num_graphs is not None and batch_num_graphs > 0:
        n = int(text_embed.numel())
        if n % int(batch_num_graphs) == 0:
            d = n // int(batch_num_graphs)
            return text_embed.view(int(batch_num_graphs), int(d))
    if text_embed.dim() == 1:
        return text_embed.view(1, -1)
    return text_embed


def _get_batch_text(batch, fallback_text_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
    if hasattr(batch, "text_embed") and batch.text_embed is not None:
        te = batch.text_embed
        bsz = getattr(batch, "num_graphs", None)
        te = _reshape_pyg_batched_text(te, bsz)
        return te

    if fallback_text_emb is not None and isinstance(fallback_text_emb, torch.Tensor):
        if fallback_text_emb.dim() == 2 and fallback_text_emb.shape[0] == getattr(batch, "num_graphs", None):
            return fallback_text_emb

    bsz = int(getattr(batch, "num_graphs", 1))
    return torch.zeros((bsz, 1), device=batch.x.device)


def _masked_bce_with_logits_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    y = y.float()
    mask = torch.isfinite(y) & (y >= 0.0) & (y <= 1.0)
    if mask.sum().item() == 0:
        return torch.tensor(0.0, device=logits.device)
    loss_elem = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, torch.nan_to_num(y, nan=0.0), reduction="none"
    )
    loss = (loss_elem * mask.float()).sum() / mask.float().sum().clamp(min=1.0)
    return loss


def _masked_multitask_accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    y = y.float()
    mask = torch.isfinite(y) & (y >= 0.0) & (y <= 1.0)
    if mask.sum().item() == 0:
        return 0.0
    pred = (torch.sigmoid(logits) >= 0.5).float()
    correct = ((pred == y) & mask).float().sum()
    acc = correct / mask.float().sum().clamp(min=1.0)
    return float(acc.item())


def _multitask_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, List[float], List[int]]:
    """
    y_true: [N, T] with missing = -1 or nan
    y_prob: [N, T] probabilities in [0,1]
    Returns: (avg_auc, per_task_auc, valid_task_ids)
    """
    if roc_auc_score is None:
        return float("nan"), [], []

    T = y_true.shape[1]
    per_task = []
    valid_ids = []
    for t in range(T):
        yt = y_true[:, t]
        yp = y_prob[:, t]

        mask = np.isfinite(yt) & (yt >= 0.0) & (yt <= 1.0)
        if mask.sum() < 2:
            continue
        yt_m = yt[mask].astype(int)
        # need both classes
        if len(np.unique(yt_m)) < 2:
            continue
        try:
            auc = roc_auc_score(yt_m, yp[mask])
        except Exception:
            continue
        if np.isfinite(auc):
            per_task.append(float(auc))
            valid_ids.append(t)

    if len(per_task) == 0:
        return float("nan"), [], []
    return float(np.mean(per_task)), per_task, valid_ids


@torch.no_grad()
def validate(
    model: nn.Module,
    valid_loader,
    valid_text_emb: Optional[torch.Tensor],
    criterion: Optional[nn.Module],
    device: torch.device,
    prediction_loss_weight: float = 1.0,
    alignment_loss_weight: float = 0.9,
    contrastive_loss_weight: float = 0.9,
):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_batches = 0

    pred_w = float(prediction_loss_weight)
    align_w = float(alignment_loss_weight)
    proto_w = float(contrastive_loss_weight)

    for batch in valid_loader:
        batch = batch.to(device)
        y = getattr(batch, "y", None)
        if y is None:
            raise RuntimeError("Batch has no labels (batch.y is None).")

        text_x = _get_batch_text(batch, valid_text_emb).to(device)

        out = model(batch, text_x, labels=y, return_alignment_loss=True, return_contrastive_loss=True)
        logits = out[0] if isinstance(out, tuple) else out
        loss_dict: Dict[str, torch.Tensor] = out[2] if isinstance(out, tuple) and len(out) >= 3 and isinstance(out[2], dict) else {}

        # pred loss
        if y.dim() >= 2 and logits.dim() == 2 and logits.size(1) > 1:
            pred_loss = _masked_bce_with_logits_loss(logits, y)
            acc = _masked_multitask_accuracy(logits, y)
        else:
            if isinstance(criterion, nn.MSELoss):
                pred_loss = criterion(logits.view_as(y.float()), y.float())
                acc = 0.0
            else:
                y1 = y.view(-1).long()
                pred_loss = (criterion(logits, y1) if criterion is not None else torch.tensor(0.0, device=device))
                preds = torch.argmax(logits, dim=1)
                acc = float((preds == y1).float().mean().item())

        align_loss = torch.nan_to_num(loss_dict.get("align", torch.tensor(0.0, device=device)), nan=0.0, posinf=0.0, neginf=0.0)
        proto_loss = torch.nan_to_num(loss_dict.get("proto", torch.tensor(0.0, device=device)), nan=0.0, posinf=0.0, neginf=0.0)

        loss = pred_w * pred_loss + align_w * align_loss + proto_w * proto_loss
        loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

        total_loss += float(loss.item())
        total_acc += float(acc)
        total_batches += 1

    avg_loss = total_loss / max(total_batches, 1)
    avg_acc = total_acc / max(total_batches, 1)
    return avg_loss, avg_acc


@torch.no_grad()
def test_eval(
    model: nn.Module,
    test_loader,
    test_text_emb: Optional[torch.Tensor],
    device: torch.device
):
    model.eval()

    all_preds = []
    all_probs = []
    all_labels = []
    all_ids = []

    for batch in test_loader:
        batch = batch.to(device)
        y = getattr(batch, "y", None)
        if y is None:
            raise RuntimeError("Batch has no labels (batch.y is None).")

        text_x = _get_batch_text(batch, test_text_emb).to(device)
        out = model(batch, text_x, labels=y, return_alignment_loss=False, return_contrastive_loss=False)
        logits = out[0] if isinstance(out, tuple) else out

        # IDs (optional)
        batch_ids = getattr(batch, "graph_id", None)
        if batch_ids is None and hasattr(batch, "id"):
            batch_ids = getattr(batch, "id")
        if batch_ids is None:
            batch_ids = list(range(len(all_ids), len(all_ids) + int(getattr(batch, "num_graphs", 1))))

        # multitask
        if y.dim() >= 2 and logits.dim() == 2 and logits.size(1) > 1:
            probs = torch.sigmoid(logits).detach().cpu().numpy()  # [B,T]
            labels = y.detach().cpu().numpy()                     # [B,T]
            preds = (probs >= 0.5).astype(int)

            all_probs.append(probs)
            all_labels.append(labels)
            all_preds.append(preds)
        else:
            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy() if logits.size(1) > 1 else torch.sigmoid(logits).detach().cpu().numpy()
            preds = torch.argmax(logits, dim=1).detach().cpu().numpy().tolist()
            labels = y.view(-1).detach().cpu().numpy().tolist()

            all_probs.extend(probs.tolist() if hasattr(probs, "tolist") else probs)
            all_preds.extend(preds)
            all_labels.extend(labels)

        # ids extend
        if isinstance(batch_ids, torch.Tensor):
            batch_ids = batch_ids.detach().cpu().numpy().tolist()
        all_ids.extend(batch_ids)

    # Metrics
    if len(all_labels) == 0:
        return 0.0, [], [], all_ids, float("nan")

    # multitask arrays?
    if isinstance(all_labels[0], np.ndarray) and all_labels[0].ndim == 2:
        Y = np.concatenate(all_labels, axis=0)
        P = np.concatenate(all_probs, axis=0)
        pred_bin = np.concatenate(all_preds, axis=0)

        avg_auc, per_task_auc, valid_task_ids = _multitask_auc(Y, P)
        # masked accuracy (overall)
        mask = np.isfinite(Y) & (Y >= 0.0) & (Y <= 1.0)
        acc = float(((pred_bin == Y) & mask).sum() / np.maximum(mask.sum(), 1))

        return acc, pred_bin.tolist(), Y.tolist(), all_ids, avg_auc

    # single-task
    labels_arr = np.array(all_labels, dtype=int)
    preds_arr = np.array(all_preds, dtype=int)
    acc = float((preds_arr == labels_arr).mean()) if labels_arr.size > 0 else 0.0

    auc = float("nan")
    if roc_auc_score is not None:
        try:
            # all_probs is prob of positive class
            probs_arr = np.array(all_probs, dtype=float)
            if len(np.unique(labels_arr)) >= 2:
                auc = float(roc_auc_score(labels_arr, probs_arr))
        except Exception:
            auc = float("nan")

    return acc, all_preds, all_labels, all_ids, auc


def plot_and_save_confusion_matrix(y_true, y_pred, save_path: str, normalize: Optional[str] = None, num_classes: int = 2):
    """
    For single-task classification only.
    """
    if confusion_matrix is None:
        return

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    if normalize == "true":
        cm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-12)

    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(num_classes)
    plt.xticks(tick_marks, tick_marks)
    plt.yticks(tick_marks, tick_marks)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


class ProtoInterpretVisualizer:
    """
    Placeholder to keep compatibility with existing main.py.
    If you rely on interpretation for multitask, you may need to update it later.
    """
    def __init__(self, model, device=None, layer_idx: int = 2):
        self.model = model
        self.device = device
        self.layer_idx = layer_idx

    def visualize_graph_prototype(self, mol, graph_data, proto_index: int, save_path: str, k_hops: int = 2):
        # Keep existing interface but do nothing fancy here.
        # The original project may provide a richer implementation.
        node_importance = [0.0] * int(getattr(graph_data, "num_nodes", 0) or 0)
        return node_importance
