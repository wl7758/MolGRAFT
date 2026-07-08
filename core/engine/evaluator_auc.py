# -*- coding: utf-8 -*-
"""core/engine/evaluator_auc.py (patched FINAL)

解决你现在这个报错的根因：
- 训练时每个 batch 的图数量(比如 64) 与你在 validate_regression 里喂给模型的 text_emb 数量(比如整套 valid=420)
  不一致，导致 MultiheadAttention 在 reshape 时崩溃（你看到的 size=16384 正好对应 1*64*256）。

修复策略：
1) validate / validate_regression / eval_regression 优先使用 PyG Batch 自带的 batch.text_embed
   （loaddata_unified.py 已经把每个 graph 的文本 embedding 存进 Data.text_embed）。
2) 若 batch 没有 text_embed，才退回到外部传入的 *_text_embeddings，并尽可能按 batch 的索引切片。
3) 兼容不同模型 forward 签名（有的支持 stage/epoch/num_epochs，有的不支持），自动过滤不支持的 kwargs。

把这个文件替换到：core/engine/evaluator_auc.py
"""

import inspect
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def compute_auc(y_true, y_score):
    """Compute ROC-AUC; return None if invalid."""
    try:
        return roc_auc_score(y_true, y_score)
    except Exception:
        return None


def _filter_kwargs_for_callable(fn, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filter kwargs by callable signature (best-effort)."""
    try:
        sig = inspect.signature(fn)
        allowed = set(sig.parameters.keys())
        if "kwargs" in allowed or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return dict(kwargs)
        return {k: v for k, v in kwargs.items() if k in allowed}
    except Exception:
        return dict(kwargs)


def _call_model(model, data, text_emb, **maybe_kwargs):
    """Call model(data, text_emb, **kwargs) with kw filtering for model.forward."""
    forward = getattr(model, "forward", model)
    filt = _filter_kwargs_for_callable(forward, maybe_kwargs)
    try:
        return model(data, text_emb, **filt)
    except TypeError:
        # 最稳妥兜底：只传必需的两个位置参数
        return model(data, text_emb)


def _get_batch_text_emb(
    data,
    global_text_emb: Optional[torch.Tensor],
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Prefer batch.text_embed; else try slicing global_text_emb by batch indices; else fallback."""
    te = getattr(data, "text_embed", None)
    if te is not None:
        return te.to(device)

    if global_text_emb is None:
        return None

    # try index-based slicing
    idx = None
    for key in ("idx", "graph_idx", "mol_idx", "data_idx", "indices"):
        v = getattr(data, key, None)
        if v is None:
            continue
        if torch.is_tensor(v):
            idx = v
        elif isinstance(v, (list, tuple, np.ndarray)):
            idx = torch.as_tensor(v)
        if idx is not None:
            break

    if idx is not None:
        idx = idx.long().to("cpu")
        if torch.is_tensor(global_text_emb):
            return global_text_emb[idx].to(device)

    # if shapes already match, accept as-is
    if torch.is_tensor(global_text_emb):
        if hasattr(data, "num_graphs") and int(global_text_emb.shape[0]) == int(getattr(data, "num_graphs")):
            return global_text_emb.to(device)
        return global_text_emb.to(device)

    return None


def _batch_graph_ids(data) -> Optional[torch.Tensor]:
    for key in ("graph_id", "idx", "graph_idx", "mol_idx", "data_idx", "indices"):
        value = getattr(data, key, None)
        if value is None:
            continue
        if torch.is_tensor(value):
            return value.long().view(-1)
        if isinstance(value, (list, tuple, np.ndarray)):
            return torch.as_tensor(value, dtype=torch.long).view(-1)
    return None


def _get_descriptor_features(data, cfg, device: torch.device) -> Optional[torch.Tensor]:
    if not isinstance(cfg, dict):
        return None
    model_args = cfg.get("model_args", {}) or {}
    if not (
        bool(cfg.get("enable_descriptor_fusion_branch", False))
        or bool(model_args.get("enable_descriptor_fusion_branch", False))
    ):
        return None
    targets = cfg.get("_descriptor_fusion_targets", None)
    if targets is None:
        return None
    graph_ids = _batch_graph_ids(data)
    if graph_ids is None:
        return None
    if torch.is_tensor(targets):
        graph_ids = graph_ids.to(targets.device)
        desc = targets.index_select(0, graph_ids).to(device)
    else:
        graph_ids = graph_ids.cpu()
        desc = torch.as_tensor(np.asarray(targets), dtype=torch.float32).index_select(0, graph_ids).to(device)
    y = getattr(data, "y", None)
    if y is not None and desc.size(0) != y.view(-1).numel():
        return None
    return desc


def _extract_text_embeddings(
    text_embeddings: Optional[torch.Tensor],
    valid_text_embeddings: Optional[torch.Tensor],
    test_text_embeddings: Optional[torch.Tensor],
    kwargs: Dict[str, Any],
) -> Optional[torch.Tensor]:
    if text_embeddings is not None:
        return text_embeddings
    if valid_text_embeddings is not None:
        return valid_text_embeddings
    if test_text_embeddings is not None:
        return test_text_embeddings
    # 兼容老调用方式
    return kwargs.get("valid_text_embeddings") or kwargs.get("test_text_embeddings") or kwargs.get("text_embeddings")


def _unpack_model_output(out):
    if isinstance(out, dict):
        for k in ("logits", "pred", "prediction", "y_pred", "out"):
            if k in out:
                return out[k]
        # fallback: first tensor
        for v in out.values():
            if torch.is_tensor(v):
                return v
        return out
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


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


@torch.no_grad()
def validate(
    model,
    data_loader,
    criterion,
    device,
    num_classes: int = 2,
    text_embeddings: Optional[torch.Tensor] = None,
    valid_text_embeddings: Optional[torch.Tensor] = None,
    test_text_embeddings: Optional[torch.Tensor] = None,
    stage: str = "val",
    epoch: int = 0,
    num_epochs: int = 1,
    **kwargs,
) -> Tuple[float, float, Optional[float]]:
    """Classification validate: returns (loss, acc, auc)."""
    model.eval()

    te_global = _extract_text_embeddings(text_embeddings, valid_text_embeddings, test_text_embeddings, kwargs)
    cfg = kwargs.get("config", kwargs.get("cfg", None))

    losses = []
    correct = 0
    total = 0
    y_true_all = []
    y_score_all = []

    for data in data_loader:
        data = data.to(device)
        text_emb = _get_batch_text_emb(data, te_global, device)
        descriptor_features = _get_descriptor_features(data, cfg, device)

        out = _call_model(
            model,
            data,
            text_emb,
            stage=stage,
            epoch=epoch,
            num_epochs=num_epochs,
            descriptor_features=descriptor_features,
        )
        logits = _unpack_model_output(out)

        y = getattr(data, "y", None)
        if y is None:
            continue
        y = y.view(-1).to(device)
        y_int = y.long()

        # logits shape
        if logits.dim() == 1:
            logits = logits.view(-1, 1)

        loss = (criterion(logits.view(-1), y.float()) if logits.size(-1)==1 else criterion(logits, y_int))
        losses.append(loss.detach().item())

        # pred
        if logits.size(-1) == 1:
            probs = torch.sigmoid(logits.view(-1))
            preds = (probs >= 0.5).long()
            y_score = probs.detach().cpu().numpy()
        else:
            probs = torch.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1)
            # take class-1 score if binary; else None
            if probs.size(-1) >= 2:
                y_score = probs[:, 1].detach().cpu().numpy()
            else:
                y_score = None

        correct += int((preds == y_int).sum().item())
        total += int(y.numel())

        y_true_all.append(y_int.detach().cpu().numpy())
        if y_score is not None:
            y_score_all.append(y_score)

    avg_loss = float(np.mean(losses)) if losses else 0.0
    acc = float(correct / max(total, 1))

    auc = None
    if y_true_all and y_score_all:
        y_true = np.concatenate(y_true_all, axis=0)
        y_score = np.concatenate(y_score_all, axis=0)
        auc = compute_auc(y_true, y_score)

    return avg_loss, acc, auc


@torch.no_grad()
def test_eval(
    model,
    data_loader,
    criterion,
    device,
    num_classes: int = 2,
    text_embeddings: Optional[torch.Tensor] = None,
    test_text_embeddings: Optional[torch.Tensor] = None,
    stage: str = "test",
    epoch: int = 0,
    num_epochs: int = 1,
    **kwargs,
) -> Tuple[float, float, Optional[float]]:
    """Classification test: same outputs as validate."""
    return validate(
        model=model,
        data_loader=data_loader,
        criterion=criterion,
        device=device,
        num_classes=num_classes,
        text_embeddings=text_embeddings,
        test_text_embeddings=test_text_embeddings,
        stage=stage,
        epoch=epoch,
        num_epochs=num_epochs,
        **kwargs,
    )


@torch.no_grad()
def validate_regression(
    model,
    data_loader,
    criterion,
    device,
    valid_text_embeddings: Optional[torch.Tensor] = None,
    text_embeddings: Optional[torch.Tensor] = None,
    test_text_embeddings: Optional[torch.Tensor] = None,
    stage: str = "val",
    epoch: int = 0,
    num_epochs: int = 1,
    **kwargs,
) -> Tuple[float, float, float]:
    """Regression validate: returns (loss, rmse, mae)."""
    model.eval()

    te_global = _extract_text_embeddings(text_embeddings, valid_text_embeddings, test_text_embeddings, kwargs)
    cfg = kwargs.get("config", kwargs.get("cfg", None))
    use_y_std, y_mean, y_std = _target_standardization(cfg)

    losses = []
    preds_all = []
    ys_all = []

    for data in data_loader:
        data = data.to(device)
        text_emb = _get_batch_text_emb(data, te_global, device)
        descriptor_features = _get_descriptor_features(data, cfg, device)

        out = _call_model(
            model,
            data,
            text_emb,
            stage=stage,
            epoch=epoch,
            num_epochs=num_epochs,
            descriptor_features=descriptor_features,
        )
        pred = _unpack_model_output(out)
        pred = pred.view(-1)

        y = getattr(data, "y", None)
        if y is None:
            continue
        y = y.view(-1).float().to(device)

        if criterion is not None:
            y_for_loss = (y - y_mean) / y_std if use_y_std else y
            loss = criterion(pred, y_for_loss)
            losses.append(loss.detach().item())

        pred_for_metric = pred * y_std + y_mean if use_y_std else pred
        preds_all.append(pred_for_metric.detach().cpu().numpy())
        ys_all.append(y.detach().cpu().numpy())

    avg_loss = float(np.mean(losses)) if losses else 0.0

    if preds_all and ys_all:
        p = np.concatenate(preds_all, axis=0)
        t = np.concatenate(ys_all, axis=0)
        rmse = float(np.sqrt(np.mean((p - t) ** 2)))
        mae = float(np.mean(np.abs(p - t)))
    else:
        rmse, mae = float("inf"), float("inf")

    return avg_loss, abs(rmse), abs(mae)


@torch.no_grad()
def eval_regression(
    model,
    data_loader,
    device,
    test_text_embeddings: Optional[torch.Tensor] = None,
    text_embeddings: Optional[torch.Tensor] = None,
    stage: str = "test",
    epoch: int = 0,
    num_epochs: int = 1,
    **kwargs,
) -> Tuple[float, float]:
    """Regression test: returns (rmse, mae)."""
    model.eval()

    te_global = _extract_text_embeddings(text_embeddings, None, test_text_embeddings, kwargs)
    cfg = kwargs.get("config", kwargs.get("cfg", None))
    use_y_std, y_mean, y_std = _target_standardization(cfg)

    preds_all = []
    ys_all = []

    for data in data_loader:
        data = data.to(device)
        text_emb = _get_batch_text_emb(data, te_global, device)
        descriptor_features = _get_descriptor_features(data, cfg, device)

        out = _call_model(
            model,
            data,
            text_emb,
            stage=stage,
            epoch=epoch,
            num_epochs=num_epochs,
            descriptor_features=descriptor_features,
        )
        pred = _unpack_model_output(out)
        pred = pred.view(-1)

        y = getattr(data, "y", None)
        if y is None:
            continue
        y = y.view(-1).float().to(device)

        pred_for_metric = pred * y_std + y_mean if use_y_std else pred
        preds_all.append(pred_for_metric.detach().cpu().numpy())
        ys_all.append(y.detach().cpu().numpy())

    if preds_all and ys_all:
        p = np.concatenate(preds_all, axis=0)
        t = np.concatenate(ys_all, axis=0)
        rmse = float(np.sqrt(np.mean((p - t) ** 2)))
        mae = float(np.mean(np.abs(p - t)))
    else:
        rmse, mae = float("inf"), float("inf")

    return abs(rmse), abs(mae)
