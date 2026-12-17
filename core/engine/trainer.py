# -*- coding: utf-8 -*-
"""
core/engine/trainer.py (v6)

你现在看到：
- val logits mean/std = 0/0, prob = 0.5/0
- grad_norm = nan
=> 典型是：forward 内部某处出现 NaN，但被“输出兜底”掩盖，导致梯度也 NaN，模型很快崩掉。

v5 修复点：
1) pred-only 期间（align/proto 权重为 0）**不计算对齐/对比损失分支**：
   - return_alignment_loss=False, return_contrastive_loss=False
   - 避免这些分支里的数值问题污染梯度
2) 每个 batch backward 后检查 gradient 是否 finite：
   - 若发现 NaN/Inf grad：跳过 optimizer.step，并计入 skipped_grad
3) 打印 used/skipped 以及 skipped_grad

覆盖到：
<项目根目录>/core/engine/trainer.py
"""

from __future__ import annotations

from typing import Tuple, Optional
import inspect

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


def _target_standardization(cfg):
    cfg = cfg or {}
    enabled = bool(cfg.get("_regression_target_standardize", False))
    if not enabled:
        return False, 0.0, 1.0
    mean = float(cfg.get("_regression_target_mean", 0.0))
    std = float(cfg.get("_regression_target_std", 1.0))
    if abs(std) < 1e-8:
        std = 1.0
    return True, mean, std


def _signature_keys(model_class) -> set:
    sig = inspect.signature(model_class.__init__)
    keys = set()
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return {"__accept_all__"}
        keys.add(name)
    return keys


def _ensure_defaults(model_args: dict) -> dict:
    a = dict(model_args or {})
    task_type = str(a.get("task_type", "classification")).lower()

    if task_type == "classification":
        if "num_classes" not in a and "n_classes" not in a and "out_dim" not in a:
            a["num_classes"] = int(a.get("num_output_dim", 2) or 2)

    a.setdefault("gnn_layers", a.get("num_layers", 4))
    a.setdefault("hidden_dim", a.get("gnn_hidden_dim", 256))
    a.setdefault("proto_topk", a.get("proto_top_k", 5))
    a.setdefault("proto_tau", a.get("temperature", 0.07))
    a.setdefault("num_prototypes_per_class", a.get("num_proto_per_class", a.get("protos_per_class", 5)))

    return a


def _translate_args_for_author_model(model_class, model_args: dict) -> dict:
    allowed = _signature_keys(model_class)
    a = _ensure_defaults(model_args)

    if "gnn_hidden_dims" in allowed and "gnn_hidden_dims" not in a:
        L = int(a.get("gnn_layers", 4))
        d = int(a.get("hidden_dim", 256))
        a["gnn_hidden_dims"] = tuple([d] * L)

    if "text_input_projection_dim" in allowed and "text_input_projection_dim" not in a:
        if "text_output_dim" in a:
            a["text_input_projection_dim"] = int(a["text_output_dim"])
        else:
            a["text_input_projection_dim"] = int(a.get("hidden_dim", 256))

    if "text_hidden_dim" in allowed and "text_hidden_dim" not in a:
        a["text_hidden_dim"] = int(a.get("hidden_dim", 256))

    if "num_proto_per_class" in allowed and "num_proto_per_class" not in a:
        a["num_proto_per_class"] = int(a.get("num_prototypes_per_class", 5))

    if "proto_top_k" in allowed and "proto_top_k" not in a:
        a["proto_top_k"] = int(a.get("proto_topk", 5))

    if "temperature" in allowed and "temperature" not in a:
        a["temperature"] = float(a.get("proto_tau", 0.07))

    if "num_classes" in allowed and "num_classes" not in a:
        a["num_classes"] = int(a.get("num_output_dim", 2) or 2)

    for k in ("enable_paper_objectives", "enable_contrastive_loss", "enable_modal_proto_alignment"):
        if k in allowed and k not in a:
            a[k] = True

    if "__accept_all__" in allowed:
        return a

    safe = {}
    dropped = []
    for k, v in a.items():
        if k in allowed:
            safe[k] = v
        else:
            dropped.append(k)
    if dropped:
        print(f"[WARN] Dropping unsupported model_args keys for {model_class.__name__}: {dropped}")
    return safe


def _print_key_model_args(safe_args: dict):
    keys = [
        "gnn_hidden_dims", "gnn_type",
        "text_input_projection_dim", "text_hidden_dim", "text_num_layers",
        "cross_modal_update_scale",
        "num_classes",
        "num_proto_per_class", "proto_top_k", "temperature",
        "enable_multilayer_supervision", "enable_modal_proto_alignment", "enable_contrastive_loss",
    ]
    msg = {k: safe_args.get(k, None) for k in keys if k in safe_args}
    print(f"[INFO] Model init args (key subset): {msg}")


def init_model_and_optimizer(
    model_class,
    model_args: dict,
    lr: float,
    weight_decay: float,
    cosine_Tmax: int,
    device: torch.device,
    config: Optional[dict] = None,
    train_loader=None,
):
    safe_args = _translate_args_for_author_model(model_class, model_args)
    _print_key_model_args(safe_args)

    model = model_class(**safe_args)
    if config and "readout" in config:
        from models.readout import configure_readout
        configure_readout(model, config, train_loader)
    model.to(device)

    task_type = str((model_args or {}).get("task_type", "classification")).lower()
    if task_type == "regression":
        cfg = config or {}
        loss_name = str(cfg.get("regression_loss", "mse")).strip().lower()
        if loss_name in {"smoothl1", "smooth_l1", "huber"}:
            beta = float(cfg.get("smoothl1_beta", cfg.get("huber_beta", 1.0)))
            criterion = nn.SmoothL1Loss(beta=beta)
        elif loss_name in {"l1", "mae"}:
            criterion = nn.L1Loss()
        else:
            criterion = nn.MSELoss()
    elif task_type == "multitask":
        criterion = nn.BCEWithLogitsLoss(reduction="none")
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    cosine_Tmax = int(cosine_Tmax) if cosine_Tmax and int(cosine_Tmax) > 0 else 100
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cosine_Tmax)

    return model, criterion, optimizer, scheduler


from core.audit import finite as audit_finite, fail as audit_fail
import numpy as np


def _compute_binary_class_weights(train_loader) -> Optional[torch.Tensor]:
    cnt0, cnt1 = 0, 0
    for batch in train_loader.dataset:
        y = batch.y.view(-1)
        for v in y.detach().cpu().numpy().tolist():
            try:
                iv = int(v)
            except Exception:
                continue
            if iv == 0:
                cnt0 += 1
            elif iv == 1:
                cnt1 += 1
            else:
                return None  # multiclass CE must not receive binary weights
    total = cnt0 + cnt1
    if total == 0 or cnt0 == 0 or cnt1 == 0:
        return None
    w0 = total / (2.0 * cnt0)
    w1 = total / (2.0 * cnt1)
    return torch.tensor([w0, w1], dtype=torch.float32)


def configure_class_weights(criterion, loader, device):
    if isinstance(criterion, nn.CrossEntropyLoss) and not getattr(criterion, '_weights_initialized', False):
        if criterion.weight is None:
            weight = _compute_binary_class_weights(loader)
            if weight is not None:
                criterion.weight = weight.to(device)
        criterion._weights_initialized = True
    return criterion


def _linear_warmup(epoch: int, warmup_epochs: int) -> float:
    if warmup_epochs <= 0:
        return 1.0
    if epoch >= warmup_epochs:
        return 1.0
    return float(epoch + 1) / float(warmup_epochs)


def _aux_decay_scale(cfg: Optional[dict], epoch: int) -> float:
    if not cfg:
        return 1.0
    if not _cfg_bool(cfg, "enable_aux_loss_decay", False):
        return 1.0
    start = int(_cfg_float(cfg, "aux_decay_start_epoch", 50))
    end = int(_cfg_float(cfg, "aux_decay_end_epoch", 90))
    final_scale = float(_cfg_float(cfg, "aux_decay_final_scale", 0.0))
    final_scale = min(max(final_scale, 0.0), 1.0)
    current_epoch = int(epoch) + 1
    if current_epoch <= start:
        return 1.0
    if current_epoch >= end:
        return final_scale
    span = max(1, end - start)
    progress = float(current_epoch - start) / float(span)
    return (1.0 - progress) + progress * final_scale


def _grad_norm_of_last_classifier(model) -> Optional[float]:
    layer = getattr(model, "layer_classifiers", None)
    if layer is None:
        return None
    try:
        last = layer[-1]
        total = 0.0
        for p in last.parameters():
            if p.grad is None:
                continue
            g = p.grad.detach()
            n = torch.norm(g)
            total += float(n.item())
        return total
    except Exception:
        return None


def _has_nonfinite_grad(model) -> bool:
    for p in model.parameters():
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            return True
    return False


def _uncertainty_term(raw_loss: torch.Tensor, log_var: torch.Tensor, base_weight: float) -> torch.Tensor:
    s = torch.clamp(log_var, min=-5.0, max=5.0)
    return float(base_weight) * (torch.exp(-s) * raw_loss + s)


def _cfg_bool(cfg: Optional[dict], key: str, default: bool = False) -> bool:
    if not isinstance(cfg, dict):
        return default
    return bool(cfg.get(key, default))


def _cfg_float(cfg: Optional[dict], key: str, default: float = 0.0) -> float:
    if not isinstance(cfg, dict):
        return float(default)
    return float(cfg.get(key, default))


def _cfg_dict(cfg: Optional[dict], key: str) -> dict:
    if not isinstance(cfg, dict):
        return {}
    value = cfg.get(key, {}) or {}
    return value if isinstance(value, dict) else {}


def _staged_training_state(model, cfg: Optional[dict], epoch: int):
    stage_cfg = _cfg_dict(cfg, "staged_training")
    if not bool(stage_cfg.get("enabled", False)):
        return "none", True

    stage1_epochs = int(stage_cfg.get("stage1_epochs", 30))
    stage2_epochs = int(stage_cfg.get("stage2_epochs", 30))
    if epoch < stage1_epochs:
        if hasattr(model, "use_cross_attention"):
            model.use_cross_attention = False
        return "stage1_graph_pred", False
    if epoch < stage1_epochs + stage2_epochs:
        if hasattr(model, "use_cross_attention"):
            model.use_cross_attention = True
        return "stage2_cross_pred", False

    if hasattr(model, "use_cross_attention"):
        model.use_cross_attention = True
    return "stage3_aux", True


def _value_proto_loss(model, features: torch.Tensor, y: torch.Tensor, cfg: Optional[dict], device: torch.device):
    protos = getattr(model, "value_proto_vectors", None)
    edges = (cfg or {}).get("_value_proto_bin_edges", None) if isinstance(cfg, dict) else None
    if protos is None or edges is None or features is None:
        return torch.tensor(0.0, device=device)

    features = torch.where(torch.isfinite(features), features, torch.zeros_like(features))
    y = y.float().view(-1).to(device)
    edges_t = torch.tensor(edges, dtype=torch.float32, device=device)
    bin_ids = torch.bucketize(y, edges_t).long()
    bin_ids = torch.clamp(bin_ids, min=0, max=protos.size(0) - 1)

    flat_proto = protos.view(-1, protos.size(-1))
    z = F.normalize(features, dim=-1)
    p = F.normalize(flat_proto, dim=-1)
    temp = max(float(getattr(model, "value_proto_temperature", 0.1)), 1e-4)
    sim = torch.matmul(z, p.t()) / temp
    sim_bins = sim.view(features.size(0), protos.size(0), protos.size(1)).amax(dim=-1)
    return F.cross_entropy(sim_bins, bin_ids)


def _pairwise_regression_ranking_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    pred = pred.view(-1)
    target = target.view(-1)
    if pred.numel() < 2:
        return pred.new_tensor(0.0)

    target_diff = target.unsqueeze(0) - target.unsqueeze(1)
    pred_diff = pred.unsqueeze(0) - pred.unsqueeze(1)
    pair_mask = torch.triu(torch.ones_like(target_diff, dtype=torch.bool), diagonal=1)
    pair_mask = pair_mask & (target_diff.abs() > float(margin))
    if not bool(pair_mask.any()):
        return pred.new_tensor(0.0)

    sign = torch.sign(target_diff[pair_mask])
    ordered_diff = pred_diff[pair_mask]
    return F.softplus(-sign * ordered_diff).mean()


def _batch_graph_ids(batch) -> Optional[torch.Tensor]:
    for key in ("graph_id", "idx", "graph_idx", "mol_idx", "data_idx", "indices"):
        if not hasattr(batch, key):
            continue
        value = getattr(batch, key)
        if value is None:
            continue
        if not torch.is_tensor(value):
            value = torch.as_tensor(value)
        return value.long().view(-1)
    return None


def _descriptor_aux_enabled(config: Optional[dict]) -> bool:
    if not isinstance(config, dict):
        return False
    if bool(config.get("enable_descriptor_auxiliary_loss", False)):
        return True
    model_args = config.get("model_args", {}) or {}
    return bool(model_args.get("enable_descriptor_auxiliary_loss", False))


def _descriptor_fusion_enabled(config: Optional[dict]) -> bool:
    if not isinstance(config, dict):
        return False
    if bool(config.get("enable_descriptor_fusion_branch", False)):
        return True
    model_args = config.get("model_args", {}) or {}
    return bool(model_args.get("enable_descriptor_fusion_branch", False))


def _conflict_params(model, max_params: int = 32):
    wanted = ("gnn", "molmcl", "cross", "graph_to_fusion", "text_to_fusion", "text_projection")
    params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(token in name for token in wanted):
            params.append(p)
        if len(params) >= max_params:
            break
    return params


def _grad_cosine(pred_loss: torch.Tensor, aux_loss: torch.Tensor, params) -> Optional[float]:
    if not params:
        return None
    pred_grads = torch.autograd.grad(pred_loss, params, retain_graph=True, allow_unused=True)
    aux_grads = torch.autograd.grad(aux_loss, params, retain_graph=True, allow_unused=True)
    dot = pred_loss.new_tensor(0.0)
    pred_norm = pred_loss.new_tensor(0.0)
    aux_norm = pred_loss.new_tensor(0.0)
    used = 0
    for gp, ga in zip(pred_grads, aux_grads):
        if gp is None or ga is None:
            continue
        gp = gp.reshape(-1)
        ga = ga.reshape(-1)
        dot = dot + torch.dot(gp, ga)
        pred_norm = pred_norm + torch.dot(gp, gp)
        aux_norm = aux_norm + torch.dot(ga, ga)
        used += 1
    if used == 0 or pred_norm.item() <= 0.0 or aux_norm.item() <= 0.0:
        return None
    return float((dot / (pred_norm.sqrt() * aux_norm.sqrt() + 1e-12)).detach().item())


def train_one_epoch(
    model,
    train_loader,
    train_text_emb,
    optimizer,
    criterion: nn.Module,
    epoch: int,
    num_epochs: int,
    device: torch.device,
    prediction_loss_weight: float = 1.0,
    alignment_loss_weight: float = 0.0,
    contrastive_loss_weight: float = 0.0,
    warmup_epochs: int = 20,
    pred_only_epochs: int = 5,
    grad_clip_norm: float = 5.0,
    config: Optional[dict] = None,
    descriptor_aux_targets: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    model.train()
    if getattr(model, 'layer_aggregation_logits', None) is not None:
        print(f'[INFO] Epoch {epoch+1} layer_weights={torch.softmax(model.layer_aggregation_logits.detach(), dim=0).cpu().tolist()}')

    # 回归任务：criterion=MSELoss/L1Loss/SmoothL1Loss（init_model_and_optimizer 已设置）
    is_reg = isinstance(criterion, (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss))
    use_y_std, y_mean, y_std = _target_standardization(config)
    stage_name, stage_aux_allowed = _staged_training_state(model, config, epoch)

    if epoch < int(pred_only_epochs):
        eff_align_w = 0.0
        eff_proto_w = 0.0
    else:
        warm = _linear_warmup(epoch - int(pred_only_epochs), int(warmup_epochs))
        eff_align_w = float(alignment_loss_weight) * warm
        eff_proto_w = float(contrastive_loss_weight) * warm
    if not stage_aux_allowed:
        eff_align_w = 0.0
        eff_proto_w = 0.0
    aux_decay = _aux_decay_scale(config, epoch)
    eff_align_w *= aux_decay
    eff_proto_w *= aux_decay
    eff_pred_w = float(prediction_loss_weight)
    value_proto_base_w = _cfg_float(config, "value_proto_loss_weight", _cfg_float(config, "lambda_value_proto", 0.0))
    eff_value_proto_w = float(value_proto_base_w if stage_aux_allowed and epoch >= int(pred_only_epochs) else 0.0) * aux_decay
    rank_base_w = _cfg_float(config, "rank_loss_weight", _cfg_float(config, "lambda_rank", 0.0))
    eff_rank_w = float(rank_base_w if is_reg and _cfg_bool(config, "enable_pairwise_ranking_loss", False) else 0.0)
    desc_aux_base_w = _cfg_float(config, "descriptor_aux_loss_weight", _cfg_float(config, "lambda_desc", 0.0))
    eff_desc_aux_w = float(
        desc_aux_base_w
        if (
            is_reg
            and _descriptor_aux_enabled(config)
            and descriptor_aux_targets is not None
            and stage_aux_allowed
            and epoch >= int(pred_only_epochs)
        )
        else 0.0
    ) * aux_decay
    # 回归任务（论文实现）也允许启用 align/proto：align 用 KL(alpha_g||alpha_t)，proto 用 K-means 伪类对比。

    configure_class_weights(criterion, train_loader, device)
    if isinstance(criterion, nn.CrossEntropyLoss):
        print(f'[INFO] Epoch {epoch+1} criterion.weight={criterion.weight}')

    total_loss = 0.0
    correct = 0
    total = 0
    # 回归指标累积
    se_sum = 0.0  # squared error sum
    ae_sum = 0.0  # absolute error sum
    n_batches = 0
    skipped = 0
    skipped_grad = 0
    conflict_checked = 0
    conflict_blocked = 0

    first_batch_logged = False
    first_logits_mean = None
    first_logits_std = None

    for batch in train_loader:
        batch = batch.to(device)
        y = batch.y.view(-1)

        te = getattr(batch, "text_embed", None)
        if te is None:
            te = train_text_emb

        if isinstance(te, dict):
            te = te.get("emb", te.get("text_emb", te.get("x", None)))
        if isinstance(te, (tuple, list)) and len(te) == 1:
            te = te[0]

        if isinstance(te, torch.Tensor) and te.dim() == 3 and te.size(1) == 1:
            te = te.squeeze(1)

        optimizer.zero_grad(set_to_none=True)

        graph_ids = _batch_graph_ids(batch)
        descriptor_features = None
        if (
            descriptor_aux_targets is not None
            and graph_ids is not None
            and _descriptor_fusion_enabled(config)
        ):
            graph_ids_for_desc = graph_ids.to(descriptor_aux_targets.device)
            if graph_ids_for_desc.numel() == y.view(-1).numel():
                descriptor_features = descriptor_aux_targets.index_select(0, graph_ids_for_desc).to(device)

        # ✅ pred-only 期间不计算 aux 分支
        want_aux = ((eff_align_w > 0.0) or (eff_proto_w > 0.0) or (eff_desc_aux_w > 0.0))
        out = model(
            batch, te, labels=(None if is_reg else y),
            return_alignment_loss=bool(want_aux),
            return_contrastive_loss=bool(want_aux),
            descriptor_features=descriptor_features,
        )

        if model.structural_prototype is not None:
            prediction = out[0] if isinstance(out, (tuple, list)) else out
            model.structural_prototype.stage(batch.graph_id, batch.y, prediction, is_reg,
                                             (use_y_std, y_mean, y_std))

        if isinstance(out, (tuple, list)):
            logits = out[0]
            graph_features = out[1] if len(out) >= 2 else None
            loss_dict = out[2] if (len(out) >= 3 and isinstance(out[2], dict)) else {}
        else:
            logits = out
            graph_features = None
            loss_dict = {}

        # logits 若 NaN/Inf：跳过
        audit_finite(logits, "logits", model, batch)

        if not first_batch_logged:
            with torch.no_grad():
                first_logits_mean = float(logits.mean().item())
                first_logits_std = float(logits.std().item())
            first_batch_logged = True

        # pred loss
        if is_reg:
            logits_flat = logits.view(-1)
            y_float = y.float().view(-1)
            y_for_loss = (y_float - y_mean) / y_std if use_y_std else y_float
            pred_loss = criterion(logits_flat, y_for_loss)
        else:
            pred_loss = criterion(logits, y.long())
        pred_loss = audit_finite(pred_loss, "pred_loss", model, batch)

        align_loss = torch.tensor(0.0, device=device)
        proto_loss = torch.tensor(0.0, device=device)
        if want_aux and isinstance(loss_dict, dict):
            align_loss = audit_finite(loss_dict.get("align", align_loss), "align", model, batch)
            proto_loss = audit_finite(loss_dict.get("proto", proto_loss), "proto", model, batch)

        if n_batches == 0:
            for name, weight, aux in (("align", eff_align_w, align_loss), ("proto", eff_proto_w, proto_loss)):
                if weight > 0:
                    if not aux.requires_grad:
                        audit_fail(model, f"Enabled {name} loss has no gradient path", batch)
                    grads = torch.autograd.grad(aux, [p for p in model.parameters() if p.requires_grad], retain_graph=True, allow_unused=True)
                    norm = sum(float(g.detach().square().sum()) for g in grads if g is not None)
                    if not np.isfinite(norm) or norm <= 0:
                        audit_fail(model, f"Enabled {name} loss has zero/non-finite gradient norm", batch)
                    print(f"[INFO] Auxiliary {name}: raw={aux.item():.6g}, weight={weight:.6g}, grad_norm={norm**0.5:.6g}")

        value_proto_loss = torch.tensor(0.0, device=device)
        if eff_value_proto_w > 0.0 and bool(getattr(model, "enable_value_aware_regression_prototypes", False)):
            value_proto_loss = _value_proto_loss(model, graph_features, y, config, device)
            value_proto_loss = audit_finite(value_proto_loss, "value_proto_loss", model, batch)

        rank_loss = torch.tensor(0.0, device=device)
        if eff_rank_w > 0.0 and is_reg:
            rank_margin = _cfg_float(config, "rank_margin", 0.2)
            rank_loss = _pairwise_regression_ranking_loss(logits_flat, y_for_loss, rank_margin)
            rank_loss = audit_finite(rank_loss, "rank_loss", model, batch)

        desc_aux_loss = torch.tensor(0.0, device=device)
        if eff_desc_aux_w > 0.0 and isinstance(loss_dict, dict):
            desc_pred = loss_dict.get("descriptor_aux_pred", None)
            graph_ids = _batch_graph_ids(batch)
            if desc_pred is not None and graph_ids is not None:
                graph_ids = graph_ids.to(descriptor_aux_targets.device)
                if graph_ids.numel() == desc_pred.size(0):
                    desc_target = descriptor_aux_targets.index_select(0, graph_ids).to(device)
                    desc_aux_loss = F.mse_loss(desc_pred, desc_target)
                    desc_aux_loss = audit_finite(desc_aux_loss, "desc_aux_loss", model, batch)

        batch_align_w = eff_align_w
        batch_proto_w = eff_proto_w
        batch_value_w = eff_value_proto_w
        batch_rank_w = eff_rank_w
        batch_desc_aux_w = eff_desc_aux_w
        if (
            _cfg_bool(config, "enable_gradient_conflict_aux", False)
            and (batch_align_w > 0.0 or batch_proto_w > 0.0 or batch_value_w > 0.0 or batch_desc_aux_w > 0.0)
        ):
            aux_for_conflict = (
                batch_align_w * align_loss
                + batch_proto_w * proto_loss
                + batch_value_w * value_proto_loss
                + batch_desc_aux_w * desc_aux_loss
            )
            if torch.isfinite(aux_for_conflict) and aux_for_conflict.detach().abs().item() > 0.0:
                cos = _grad_cosine(pred_loss, aux_for_conflict, _conflict_params(model))
                if cos is not None:
                    conflict_checked += 1
                    if cos < _cfg_float(config, "gradient_conflict_threshold", 0.0):
                        batch_align_w = 0.0
                        batch_proto_w = 0.0
                        batch_value_w = 0.0
                        batch_desc_aux_w = 0.0
                        conflict_blocked += 1

        if bool(getattr(model, "enable_uncertainty_loss_weighting", False)):
            loss = _uncertainty_term(pred_loss, model.pred_loss_log_var, eff_pred_w)
            if batch_align_w > 0.0:
                loss = loss + _uncertainty_term(align_loss, model.align_loss_log_var, batch_align_w)
            if batch_proto_w > 0.0:
                loss = loss + _uncertainty_term(proto_loss, model.proto_loss_log_var, batch_proto_w)
            if batch_value_w > 0.0:
                loss = loss + batch_value_w * value_proto_loss
            if batch_rank_w > 0.0:
                loss = loss + batch_rank_w * rank_loss
            if batch_desc_aux_w > 0.0:
                loss = loss + batch_desc_aux_w * desc_aux_loss
        else:
            loss = (
                eff_pred_w * pred_loss
                + batch_align_w * align_loss
                + batch_proto_w * proto_loss
                + batch_value_w * value_proto_loss
                + batch_rank_w * rank_loss
                + batch_desc_aux_w * desc_aux_loss
            )
        loss = audit_finite(loss, "loss", model, batch)

        audit_finite(loss, "total_loss", model, batch)

        loss.backward()

        # ✅ 如果梯度不 finite：跳过这一步更新
        if _has_nonfinite_grad(model):
            audit_fail(model, "Non-finite gradients", batch)

        if grad_clip_norm and grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))

        optimizer.step()

        total_loss += float(loss.item())
        if is_reg:
            with torch.no_grad():
                logits_flat = logits.view(-1).detach()
                y_float = y.float().view(-1).detach()
                pred_for_metric = logits_flat * y_std + y_mean if use_y_std else logits_flat
                diff = pred_for_metric - y_float
                se_sum += float((diff * diff).sum().item())
                ae_sum += float(diff.abs().sum().item())
            total += int(y.numel())
        else:
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == y.long()).sum().item())
            total += int(y.numel())
        n_batches += 1

    gn = _grad_norm_of_last_classifier(model)
    print(f"[INFO] Effective weights (epoch {epoch+1}): pred={eff_pred_w}, align={eff_align_w:.4f}, proto={eff_proto_w:.4f}, value_proto={eff_value_proto_w:.4f}, rank={eff_rank_w:.4f}, desc_aux={eff_desc_aux_w:.4f}, aux_decay={aux_decay:.4f}, stage={stage_name}")
    if conflict_checked > 0:
        print(f"[INFO] Gradient-conflict aux gate (epoch {epoch+1}): blocked={conflict_blocked}/{conflict_checked}")
    if bool(getattr(model, "enable_uncertainty_loss_weighting", False)):
        with torch.no_grad():
            pred_w = torch.exp(-torch.clamp(model.pred_loss_log_var, min=-5.0, max=5.0)).item() * eff_pred_w
            align_w = torch.exp(-torch.clamp(model.align_loss_log_var, min=-5.0, max=5.0)).item() * eff_align_w
            proto_w = torch.exp(-torch.clamp(model.proto_loss_log_var, min=-5.0, max=5.0)).item() * eff_proto_w
        print(f"[INFO] Learned loss precision: pred={pred_w:.4f}, align={align_w:.4f}, proto={proto_w:.4f}")
    print(f"[INFO] Epoch {epoch+1} batches: used={n_batches}, skipped={skipped}, skipped_grad={skipped_grad}")
    if first_batch_logged:
        print(f"[INFO] Train logits stats (batch1): mean={first_logits_mean:.6f}, std={first_logits_std:.6f}")
    if gn is not None:
        print(f"[INFO] Last classifier grad_norm (epoch {epoch+1}): {gn}")

    if n_batches == 0:
        raise RuntimeError(
            f"No valid batches at epoch {epoch+1}. skipped={skipped}, skipped_grad={skipped_grad}. "
            f"Model forward/gradients are unstable (NaN/Inf)."
        )

    avg_loss = total_loss / max(n_batches, 1)
    if is_reg:
        import math
        rmse = math.sqrt(se_sum / max(total, 1))
        mae = ae_sum / max(total, 1)
        print(f"[INFO] Regression metrics (epoch {epoch+1}): rmse={rmse:.6f}, mae={mae:.6f}")
        return avg_loss, float(rmse)
    else:
        acc = float(correct / max(total, 1))
        return avg_loss, acc
