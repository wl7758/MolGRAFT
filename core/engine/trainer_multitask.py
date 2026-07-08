#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
core/engine/trainer_multitask.py  (compat v6)

一次性修掉你现在遇到的两类大坑：
1) ❌ 模型默认 forward 返回 (logits, graph_emb)，我们之前把 graph_emb 当成 aux_loss，导致 loss 变成巨大负数并爆炸。
   ✅ 本版会优先调用：return_alignment_loss=True & return_contrastive_loss=True
      让模型返回 (logits, graph_emb, {"align":..., "proto":..., "other":...})，再按 Eq.(29) 加权。
2) ✅ 多任务标签 y 在 PyG batch 后常变成 (B*T,1)，与 logits (B,T) 不匹配。
   ✅ 本版会自动 reshape 回 (B,T)，再做 mask BCE。

另外：
- 过滤 yaml 里 model_args 的不支持字段（gnn_layers/hidden_dim/...）
- NaN/Inf 梯度检测（出现则跳过该 batch）
- 可选 grad_clip（cfg.grad_clip）
"""

from __future__ import annotations

from typing import Any, Dict, Tuple, Optional
import inspect

import torch

# -----------------------------------------------------------------------------
# Text-embedding device cache (speed): move full text embedding tensor to GPU ONCE
# -----------------------------------------------------------------------------
_TEXT_EMB_CACHE = {}

def _get_text_emb_on_device(full_text_emb, device: torch.device):
    """Ensure full_text_emb lives on `device` without per-batch CPU->GPU copies.
    Works for torch.Tensor; leaves other types unchanged.
    """
    if full_text_emb is None:
        return None
    if isinstance(full_text_emb, torch.Tensor):
        if full_text_emb.device == device:
            return full_text_emb
        key = (id(full_text_emb), str(device))
        cached = _TEXT_EMB_CACHE.get(key, None)
        if cached is not None:
            return cached
        moved = full_text_emb.to(device, non_blocking=True)
        _TEXT_EMB_CACHE[key] = moved
        return moved
    return full_text_emb
import torch.nn as nn


def _get(cfg: Dict[str, Any], *keys, default=None):
    for k in keys:
        if isinstance(cfg, dict) and k in cfg:
            return cfg[k]
    return default


def _safe_float(x, default=0.0) -> float:
    try:
        if x is None:
            return float(default)
        if isinstance(x, (float, int)):
            return float(x)
        s = str(x).strip().lower()
        if s in ("nan", "none", ""):
            return float(default)
        return float(s)
    except Exception:
        return float(default)


def _filter_model_args(model_class, model_args: Dict[str, Any]) -> Dict[str, Any]:
    try:
        sig = inspect.signature(model_class.__init__)
        allowed = set(sig.parameters.keys())
        allowed.discard("self")
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return dict(model_args or {})
        safe = {}
        dropped = []
        for k, v in (model_args or {}).items():
            if k in allowed:
                safe[k] = v
            else:
                dropped.append(k)
        if dropped:
            print(f"[WARN] Dropping unsupported model_args keys for {model_class.__name__}: {sorted(dropped)}")
        return safe
    except Exception:
        return dict(model_args or {})


def _normalize_legacy_model_args(model_args: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize legacy YAML keys to the model's expected constructor args.

    Your configs often use older names (hidden_dim/gnn_layers/prototype_dim/proto_tau/...)
    which will be silently dropped by signature-based filtering, causing the model to
    run with small defaults and underperform.

    This function converts common legacy keys into supported ones BEFORE filtering.
    """
    if not isinstance(model_args, dict):
        return {}
    a = dict(model_args)

    # ---- GNN dims ----
    if "gnn_hidden_dims" not in a:
        hidden_dim = a.get("hidden_dim", None)
        gnn_layers = a.get("gnn_layers", None)
        if hidden_dim is not None and gnn_layers is not None:
            try:
                hd = int(hidden_dim)
                L = int(gnn_layers)
                if L > 0:
                    a["gnn_hidden_dims"] = tuple([hd] * L)
            except Exception:
                pass

    # ---- Text transformer ----
    if "num_heads" not in a and "attention_heads" in a:
        a["num_heads"] = a.get("attention_heads")
    if "text_num_layers" not in a and "num_attention_layers" in a:
        a["text_num_layers"] = a.get("num_attention_layers")

    # ---- Prototypes ----
    if "num_proto_per_class" not in a and "num_prototypes_per_class" in a:
        a["num_proto_per_class"] = a.get("num_prototypes_per_class")
    if "temperature" not in a and "proto_tau" in a:
        a["temperature"] = a.get("proto_tau")

    # prototype_dim was used as the common hidden size in older configs
    if "prototype_dim" in a:
        if "fusion_hidden_dim" not in a:
            a["fusion_hidden_dim"] = a.get("prototype_dim")
        if "alignment_hidden_dim" not in a:
            a["alignment_hidden_dim"] = a.get("prototype_dim")

    # num_prototypes in older configs was often the total shared proto count.
    # If user provided it explicitly we keep it.

    # ---- Paper objective toggle ----
    # If enable_paper_objectives is true, default-enable the paper losses unless
    # the user explicitly set them.
    if bool(a.get("enable_paper_objectives", False)):
        a.setdefault("use_unified_prototypes", True)
        a.setdefault("use_alignment_unified_prototypes", True)
        a.setdefault("enable_multilayer_supervision", True)
        # alignment + inter-class contrastive are core in the paper
        a.setdefault("enable_modal_proto_alignment", True)
        a.setdefault("enable_inter_class_contrastive", True)

    # Drop legacy-only keys so they don't trigger "Dropping unsupported ..." warnings.
    for k in (
        "hidden_dim",
        "gnn_layers",
        "attention_heads",
        "num_attention_layers",
        "num_prototypes_per_class",
        "prototype_dim",
        "proto_tau",
        "text_model_type",
        "text_output_dim",
        "enable_paper_objectives",
        "proto_topk",  # common typo variant
    ):
        a.pop(k, None)

    return a


def _reshape_multitask_y(y: torch.Tensor, B: int, T: int) -> torch.Tensor:
    """
    让 y 对齐 logits 的 (B,T) 形状。
    支持：
      y: (B,T) 直接返回
      y: (B*T,1) -> (B,T)
      y: (B*T,)  -> (B,T)
      y: (T,1) 且 B=1 -> (1,T)
      y: (T,) 且 B=1 -> (1,T)
    """
    if y is None:
        return y
    if y.dim() == 2 and y.size(0) == B and y.size(1) == T:
        return y
    if y.dim() == 1 and y.numel() == B * T:
        return y.view(B, T)
    if y.dim() == 2 and y.size(1) == 1 and y.size(0) == B * T:
        return y.view(B, T)
    if B == 1:
        if y.dim() == 1 and y.numel() == T:
            return y.view(1, T)
        if y.dim() == 2 and y.size(1) == 1 and y.size(0) == T:
            return y.view(1, T)
    return y


def _multitask_bce_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    logits: [B, T]
    y:      [B, T] with {-1,0,1} where -1 means missing
    返回：(loss, valid_count)
    """
    B, T = int(logits.size(0)), int(logits.size(1))
    y = _reshape_multitask_y(y, B, T)

    mask = (y != -1) & torch.isfinite(y)
    valid = mask.sum()
    if valid.item() == 0:
        return torch.tensor(float("nan"), device=logits.device), valid

    y01 = y.clamp(0, 1).float()
    # Use element-wise BCE so we can apply per-task pos_weight (shape [T]) safely.
    # loss_matrix: [B,T]
    loss_matrix = nn.functional.binary_cross_entropy_with_logits(
        logits,
        y01,
        reduction="none",
        pos_weight=pos_weight,
    )
    loss = loss_matrix[mask].mean()
    return loss, valid


def _extract_losses_from_model_output(out) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    兼容 ProtoGNNDynamicMergingModel(multitask) 的 forward 返回：
      - 默认： (logits, graph_emb)
      - 论文loss： (logits, graph_emb, {"align":..., "proto":..., "other":...})
    """
    if isinstance(out, dict):
        logits = out.get("logits", out.get("pred", None))
        if logits is None:
            raise ValueError("Model output dict missing logits")
        losses = out.get("losses", {}) if isinstance(out.get("losses", {}), dict) else {}
        return logits, losses

    if isinstance(out, (tuple, list)):
        logits = out[0]
        losses: Dict[str, torch.Tensor] = {}
        if len(out) >= 3 and isinstance(out[2], dict):
            losses = out[2]
        return logits, losses

    return out, {}


def init_model_and_optimizer(
    *,
    model_class,
    model_args: Dict[str, Any],
    device: torch.device,
    lr: float = 8e-5,
    weight_decay: float = 1e-4,
    **kwargs,
):
    cfg = kwargs.get("cfg", {}) if isinstance(kwargs.get("cfg", {}), dict) else {}

    model_args = _normalize_legacy_model_args(model_args)
    safe_args = _filter_model_args(model_class, model_args)
    model = model_class(**safe_args).to(device)

    # multitask 用 BCEWithLogits（我们这里手写 mask BCE，所以 criterion 可空/占位）
    task_type = str(safe_args.get("task_type", _get(cfg, "task_type", default="multitask"))).lower()
    if task_type == "classification":
        criterion = nn.CrossEntropyLoss()
    elif task_type == "regression":
        criterion = nn.MSELoss()
    else:
        criterion = None

    opt_name = str(_get(cfg, "optimizer", "optim", default="adamw")).lower()
    if opt_name in ("adam", "adamw"):
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    scheduler = None
    sched = str(_get(cfg, "scheduler", default="none")).lower()
    if sched in ("cosine", "cosineannealing"):
        tmax = int(_get(cfg, "num_epochs", "epochs", default=100))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tmax)
    elif sched in ("step", "steplr"):
        step_size = int(_get(cfg, "step_size", default=30))
        gamma = _safe_float(_get(cfg, "gamma", default=0.1), 0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    return model, criterion, optimizer, scheduler


def train_one_epoch(
    *,
    model,
    loader,
    device: torch.device,
    optimizer,
    criterion,
    epoch: int,
    cfg: Optional[Dict[str, Any]] = None,
    pred_w: float = 0.9,
    align_w: float = 0.9,
    proto_w: float = 0.9,
    other_w: float = 0.0,
    **kwargs,
):
    cfg = cfg or {}
    model.train()

    grad_clip = _safe_float(_get(cfg, "grad_clip", "clip_grad_norm", default=0.0), 0.0)
    task_type = str(_get(cfg, "task_type", default=getattr(model, "task_type", "multitask"))).lower()

    total_loss = 0.0
    total_correct = 0.0
    total_count = 0.0

    used_batches = 0
    skipped_batches = 0

    full_text_emb = _get_text_emb_on_device(kwargs.get("text_emb", None), device)
    pos_weight = kwargs.get("pos_weight", None)
    if isinstance(pos_weight, torch.Tensor):
        pos_weight = pos_weight.to(device)

    for batch in loader:
        batch = batch.to(device)
        y = getattr(batch, "y", None)
        if y is None:
            skipped_batches += 1
            continue

        # text embedding per-graph
        te = None
        if full_text_emb is not None and hasattr(batch, "graph_id"):
            gid = batch.graph_id
            if isinstance(gid, torch.Tensor):
                gid = gid.to(device)
            te = full_text_emb[gid]

        # --- forward：优先请求论文loss dict ---
        out = None
        if te is not None:
            try:
                out = model(batch, te, labels=y, return_alignment_loss=True, return_contrastive_loss=True)
            except TypeError:
                out = model(batch, te, labels=y)
        else:
            # 没有 text embedding 就无法跑这个模型；这里直接抛错更清晰
            raise RuntimeError("Missing text embeddings: batch must have graph_id and text_emb must be provided.")

        logits, loss_dict = _extract_losses_from_model_output(out)

        # prediction loss
        if task_type == "multitask":
            if logits.dim() == 1:
                logits = logits.unsqueeze(1)
            pred_loss, valid = _multitask_bce_loss(logits, y, pos_weight=pos_weight)
            if not torch.isfinite(pred_loss):
                skipped_batches += 1
                continue
        elif task_type == "classification":
            y_long = y.long().view(-1)
            pred_loss = nn.functional.cross_entropy(logits, y_long)
        else:
            y_f = y.float().view_as(logits)
            pred_loss = nn.functional.mse_loss(logits, y_f)

        # --- aux losses（只从 dict 取，避免把 graph_emb 当 loss） ---
        aux_align = loss_dict.get("align", torch.tensor(0.0, device=device))
        aux_proto = loss_dict.get("proto", torch.tensor(0.0, device=device))
        aux_other = loss_dict.get("other", torch.tensor(0.0, device=device))

        # 标量化 + isfinite(all)
        def _scalar_safe(t):
            if not isinstance(t, torch.Tensor):
                return torch.tensor(float(t), device=device)
            if t.numel() > 1:
                t = t.mean()
            if not torch.isfinite(t).all():
                t = torch.tensor(0.0, device=device)
            return t

        aux_align = _scalar_safe(aux_align)
        aux_proto = _scalar_safe(aux_proto)
        aux_other = _scalar_safe(aux_other)

        loss = pred_w * pred_loss + align_w * aux_align + proto_w * aux_proto + other_w * aux_other
        if not torch.isfinite(loss).all():
            skipped_batches += 1
            continue

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        # NaN/Inf grad guard
        bad_grad = False
        for p in model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                bad_grad = True
                break
        if bad_grad:
            optimizer.zero_grad(set_to_none=True)
            skipped_batches += 1
            continue

        optimizer.step()

        used_batches += 1
        total_loss += float(loss.detach().item())

        with torch.no_grad():
            if task_type == "multitask":
                probs = torch.sigmoid(logits)
                pred = (probs >= 0.5).float()
                B, T = int(logits.size(0)), int(logits.size(1))
                y2 = _reshape_multitask_y(y, B, T)
                y01 = y2.clamp(0, 1).float()
                mask = (y2 != -1) & torch.isfinite(y2)
                if mask.any():
                    total_correct += (pred[mask] == y01[mask]).float().sum().item()
                    total_count += mask.sum().item()
            elif task_type == "classification":
                pred = logits.argmax(dim=-1).view(-1)
                y_long = y.long().view(-1)
                total_correct += (pred == y_long).float().sum().item()
                total_count += y_long.numel()

    if used_batches == 0:
        raise RuntimeError(f"No valid batches at epoch {epoch}. skipped={skipped_batches}.")

    avg_loss = total_loss / max(used_batches, 1)
    acc = (total_correct / total_count) if total_count > 0 else 0.0
    print(f"[INFO] Epoch {epoch} batches: used={used_batches}, skipped={skipped_batches}")
    return avg_loss, acc
