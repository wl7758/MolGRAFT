#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""core/engine/evaluator_multitask.py

Drop-in evaluator for multitask multilabel datasets (e.g., SIDER).

This module exports **validate** and **test_eval** because the existing
`main/main_multitask.py` imports these names.

Behavior:
- Masks missing labels: y == -1 or non-finite are ignored.
- Computes masked BCEWithLogits loss (optionally with per-task pos_weight).
- Computes masked accuracy with sigmoid threshold 0.5.
- Computes **macro ROC-AUC** per task (skips tasks that don't contain both
  classes on the evaluated split).

Notes:
- This evaluator is intentionally conservative and will return auc=None if no
  task has a valid ROC-AUC.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def _reshape_multitask_y(y: torch.Tensor, B: int, T: int) -> torch.Tensor:
    """Best-effort reshape for PyG batched multitask labels."""
    if y is None:
        return None

    if y.dim() == 2 and y.size(0) == B and y.size(1) == T:
        return y

    # common shapes:
    # - (B*T, 1)
    # - (B*T,)
    # - (B, T, 1)
    y_flat = y.view(-1)
    if y_flat.numel() == B * T:
        return y_flat.view(B, T)

    # fallback: try to infer T from total length
    if y_flat.numel() % B == 0:
        return y_flat.view(B, -1)

    # last resort: pad/truncate
    out = torch.full((B, T), -1.0, device=y.device, dtype=y.dtype)
    n = min(out.numel(), y_flat.numel())
    out.view(-1)[:n] = y_flat[:n]
    return out


def _masked_bce_with_logits(
    logits: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Masked BCEWithLogits; returns a scalar loss."""
    if not mask.any():
        # keep graph connected for backward safety, but return 0 on correct device
        return logits.sum() * 0.0

    y01 = y.clamp(0, 1).float()

    if pos_weight is None:
        return nn.functional.binary_cross_entropy_with_logits(logits[mask], y01[mask])

    # pos_weight is per-task: shape (T,). We need element-wise pos_weight.
    B, T = logits.shape
    pw = pos_weight.view(1, -1).expand(B, T)
    return nn.functional.binary_cross_entropy_with_logits(logits[mask], y01[mask], pos_weight=pw[mask])


def _masked_accuracy(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> float:
    if not mask.any():
        return 0.0
    probs = torch.sigmoid(logits)
    pred = (probs >= 0.5).float()
    y01 = y.clamp(0, 1).float()
    correct = (pred[mask] == y01[mask]).float().sum().item()
    denom = mask.sum().item()
    return float(correct / max(denom, 1.0))


def _macro_auc_skip_single_class(logits_np: np.ndarray, y_np: np.ndarray) -> Optional[float]:
    """Compute macro ROC-AUC over tasks, skipping tasks without both classes."""
    try:
        from sklearn.metrics import roc_auc_score
    except Exception:
        return None

    if logits_np.ndim != 2:
        return None

    # Numerically-stable sigmoid to avoid overflow in exp for large |logits|.
    x = logits_np.astype(np.float64, copy=False)
    probs_np = np.empty_like(x, dtype=np.float64)
    pos = x >= 0
    probs_np[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    expx = np.exp(x[~pos])
    probs_np[~pos] = expx / (1.0 + expx)
    T = probs_np.shape[1]
    aucs = []
    for t in range(T):
        yt = y_np[:, t]
        mt = np.isfinite(yt) & (yt != -1)
        if mt.sum() < 2:
            continue
        ytt = yt[mt]
        # need both classes
        if len(np.unique(ytt)) < 2:
            continue
        try:
            aucs.append(float(roc_auc_score(ytt, probs_np[mt, t])))
        except Exception:
            continue

    if len(aucs) == 0:
        return None
    return float(np.mean(aucs))


@torch.no_grad()
def _run_eval(
    *,
    model: torch.nn.Module,
    loader,
    device: torch.device,
    text_emb: torch.Tensor,
    criterion: Optional[nn.Module] = None,  # kept for API compatibility
    pos_weight: Optional[torch.Tensor] = None,
    pred_w: float = 1.0,
    align_w: float = 0.0,
    proto_w: float = 0.0,
) -> Dict[str, Any]:
    model.eval()

    if isinstance(pos_weight, torch.Tensor):
        pos_weight = pos_weight.to(device)

    total_loss = 0.0
    used_batches = 0

    all_logits = []
    all_y = []

    acc_sum = 0.0
    acc_batches = 0

    for batch in loader:
        batch = batch.to(device)
        y = getattr(batch, "y", None)
        if y is None:
            continue

        # slice text embeddings by graph_id
        if not hasattr(batch, "graph_id"):
            raise RuntimeError("Batch missing graph_id; cannot index text embeddings.")

        gid = batch.graph_id
        if isinstance(gid, torch.Tensor):
            gid_cpu = gid.detach().cpu()
            te = text_emb[gid_cpu]
        else:
            te = text_emb[gid]

        if isinstance(te, torch.Tensor) and te.device != device:
            te = te.to(device)

        # Forward with optional aux losses if supported
        out = model(batch, te, labels=y, return_alignment_loss=True, return_contrastive_loss=True)
        aux = {}
        if isinstance(out, (tuple, list)):
            logits = out[0]
            if len(out) >= 3 and isinstance(out[2], dict):
                aux = out[2]
        else:
            logits = out

        if logits.dim() == 1:
            logits = logits.unsqueeze(1)

        B, T = int(logits.size(0)), int(logits.size(1))
        y2 = _reshape_multitask_y(y, B, T)
        if y2 is None:
            continue

        mask = (y2 != -1) & torch.isfinite(y2)
        pred_loss = _masked_bce_with_logits(logits, y2, mask, pos_weight=pos_weight)

        align_loss = aux.get("align", None)
        proto_loss = aux.get("proto", None)

        # Make sure aux losses are tensors on correct device
        if not isinstance(align_loss, torch.Tensor):
            align_loss = logits.sum() * 0.0
        if not isinstance(proto_loss, torch.Tensor):
            proto_loss = logits.sum() * 0.0

        loss = pred_w * pred_loss + align_w * align_loss + proto_w * proto_loss

        total_loss += float(loss.item())
        used_batches += 1

        acc_sum += _masked_accuracy(logits, y2, mask)
        acc_batches += 1

        all_logits.append(logits.detach().cpu())
        all_y.append(y2.detach().cpu())

    avg_loss = total_loss / max(used_batches, 1)
    avg_acc = float(acc_sum / max(acc_batches, 1)) if acc_batches > 0 else 0.0

    auc = None
    if all_logits and all_y:
        logits_np = torch.cat(all_logits, dim=0).numpy()
        y_np = torch.cat(all_y, dim=0).numpy()
        auc = _macro_auc_skip_single_class(logits_np, y_np)

    return {"loss": avg_loss, "acc": avg_acc, "auc": auc}


def validate(
    *,
    model: torch.nn.Module,
    valid_loader,
    valid_text_emb: torch.Tensor,
    criterion: Optional[nn.Module],
    device: torch.device,
    prediction_loss_weight: float = 1.0,
    alignment_loss_weight: float = 0.0,
    contrastive_loss_weight: float = 0.0,
    pos_weight: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Validation hook used by main/main_multitask.py."""
    return _run_eval(
        model=model,
        loader=valid_loader,
        device=device,
        text_emb=valid_text_emb,
        criterion=criterion,
        pos_weight=pos_weight,
        pred_w=float(prediction_loss_weight),
        align_w=float(alignment_loss_weight),
        proto_w=float(contrastive_loss_weight),
    )


def test_eval(
    *,
    model: torch.nn.Module,
    test_loader,
    test_text_emb: torch.Tensor,
    device: torch.device,
    pos_weight: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Test hook used by main/main_multitask.py."""
    return _run_eval(
        model=model,
        loader=test_loader,
        device=device,
        text_emb=test_text_emb,
        criterion=None,
        pos_weight=pos_weight,
        pred_w=1.0,
        align_w=0.0,
        proto_w=0.0,
    )
