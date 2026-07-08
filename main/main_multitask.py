# -*- coding: utf-8 -*-
"""Config-aware MolGRAFT multitask training with paper-style multi-run reports."""

from __future__ import annotations

import os
import sys
import math
import argparse
import copy
import random
import csv
from typing import Any, Dict, Optional, Tuple

import torch
import numpy as np
from torch.utils.data import WeightedRandomSampler

try:
    import yaml
except Exception:
    yaml = None

from sklearn.metrics import roc_auc_score

_CUR_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_CUR_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from data_processing.loaddata_multitask import load_data  # SciBERT pipeline (separate text tensor)
from models.proto_gin_text_model_multitask import ProtoGNNDynamicMergingModel


DESCRIPTOR_AUX_NAMES = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "RingCount",
    "HeavyAtomCount",
    "FractionCSP3",
    "NumAromaticRings",
]


DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "bace": {"task": "classification", "num_classes": 2},
    "bbbp": {"task": "classification", "num_classes": 2},
    "hiv": {"task": "classification", "num_classes": 2},
    "clintox": {"task": "multilabel_classification", "num_tasks": 2},
    "tox21": {"task": "multilabel_classification", "num_tasks": 12},
    "muv": {"task": "multilabel_classification", "num_tasks": 17},
    "sider": {"task": "multilabel_classification", "num_tasks": 27},
    "toxcast": {"task": "multilabel_classification", "num_tasks": 617},
}


def _safe_get(d: Dict[str, Any], path: str, default=None):
    cur = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _pick(*values):
    for v in values:
        if v is not None:
            return v
    return None


def _get_ablation_mode(cfg: Dict[str, Any]) -> str:
    mode = _safe_get(cfg, 'ablation.mode', 'full')
    if mode is None:
        mode = 'full'
    mode = str(mode).lower().strip()
    return mode if mode in {'full', 'graph_only', 'text_only'} else 'full'


def _load_yaml_config(path: str) -> Dict[str, Any]:
    if not path:
        return {}
    if not os.path.exists(path):
        return {}
    if yaml is None:
        raise RuntimeError("PyYAML is not available, cannot load config.yaml. Please `pip install pyyaml`.")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg if isinstance(cfg, dict) else {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--config", type=str, default=os.path.join("..", "configs", "config.yaml"))
    parser.add_argument("--config_file", type=str, default=None)

    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--text_model", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)

    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--run_tag", type=str, default=None)

    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience_epoch", type=int, default=None)
    parser.add_argument("--cosine_Tmax", type=int, default=None)
    parser.add_argument("--threshold_merge", type=float, default=None)

    parser.add_argument("--lambda_pred", type=float, default=None)
    parser.add_argument("--lambda_align", type=float, default=None)
    parser.add_argument("--lambda_proto", type=float, default=None)
    parser.add_argument("--pred_only_epochs", type=int, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=None)
    parser.add_argument("--use_pos_weight", action="store_true")
    parser.add_argument("--disable_pos_weight", action="store_true")
    parser.add_argument("--pos_weight_cap", type=float, default=None)
    parser.add_argument("--init_task_bias_from_train", action="store_true")
    parser.add_argument("--task_bias_smoothing", type=float, default=None)
    parser.add_argument("--task_bias_clip", type=float, default=None)
    parser.add_argument("--task_balanced_bce", action="store_true")
    parser.add_argument("--disable_task_balanced_bce", action="store_true")
    parser.add_argument("--positive_sample_weight", type=float, default=None)
    parser.add_argument("--positive_sample_mode", type=str, default=None)
    parser.add_argument("--ranking_loss_weight", type=float, default=None)
    parser.add_argument("--label_smoothing", type=float, default=None)
    parser.add_argument("--negative_loss_weight", type=float, default=None)
    parser.add_argument("--positive_loss_weight", type=float, default=None)

    parser.add_argument("--gnn_type", type=str, default=None)
    parser.add_argument("--gnn_layers", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)

    parser.add_argument("--num_proto_per_class", type=int, default=None)
    parser.add_argument("--proto_top_k", type=int, default=None)
    parser.add_argument("--attention_heads", type=int, default=None)
    parser.add_argument("--cross_modal_update_scale", type=float, default=None)
    parser.add_argument("--ablation_mode", type=str, default=None, choices=["full", "graph_only", "text_only"])
    parser.add_argument("--concat_fusion_ablation", action="store_true")

    parser.add_argument("--enable_cross_attention", action="store_true")
    parser.add_argument("--disable_cross_attention", action="store_true")

    return parser.parse_args()


def _resolve_device(device_str: Optional[str]) -> torch.device:
    if device_str is None:
        device_str = "cuda"
    if device_str.lower() == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")



def _get_text_from_batch(batch, text_embeddings: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Fetch per-graph text embeddings for a PyG Batch.

    `batch.idx`/`batch.graph_id` is used as row indices into `text_embeddings`.
    We allow indices to live on GPU while `text_embeddings` stays on CPU (to save GPU memory).
    We perform the gather on the embedding table's device and then move the result to `device`.
    """
    # Support multiple attribute names
    if hasattr(batch, "idx"):
        idx = batch.idx
    elif hasattr(batch, "graph_id"):
        idx = batch.graph_id
    else:
        raise AttributeError("Batch has neither `idx` nor `graph_id` for text lookup.")

    if not torch.is_tensor(idx):
        idx = torch.tensor(idx, dtype=torch.long)
    idx = idx.long()

    emb_dev = text_embeddings.device
    if idx.device != emb_dev:
        idx = idx.to(emb_dev)

    out = text_embeddings.index_select(0, idx)

    if out.device != device:
        out = out.to(device, non_blocking=True)
    return out


def _batch_graph_ids(batch):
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


def _collect_loader_graph_ids(loader) -> list[int]:
    ids = []
    try:
        for batch in loader:
            batch_ids = _batch_graph_ids(batch)
            if batch_ids is not None:
                ids.extend([int(x) for x in batch_ids.detach().cpu().view(-1).tolist()])
    except Exception:
        return []
    return ids


def _get_descriptor_from_batch(batch, descriptor_features: Optional[torch.Tensor], device: torch.device):
    if descriptor_features is None:
        return None
    idx = _batch_graph_ids(batch)
    if idx is None:
        return None
    if idx.device != descriptor_features.device:
        idx = idx.to(descriptor_features.device)
    out = descriptor_features.index_select(0, idx.long())
    return out.to(device, non_blocking=True) if out.device != device else out

def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _bce_with_mask(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
    task_balanced: bool = False,
    loss_type: str = "bce",
    asl_gamma_neg: float = 4.0,
    asl_gamma_pos: float = 0.0,
    asl_clip: float = 0.05,
    asl_use_pos_weight: bool = False,
    focal_gamma: float = 2.0,
    focal_alpha: float = -1.0,
    label_smoothing: float = 0.0,
    negative_loss_weight: float = 1.0,
    positive_loss_weight: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Binary cross entropy with missing-label masking for multi-task datasets.

    Some data pipelines may flatten labels to shape [B*T]. If logits is [B, T],
    we reshape labels back to [B, T] when numel matches.
    Missing labels are encoded as -1.
    """
    if labels is None:
        raise ValueError("labels is None")
    if torch.is_tensor(labels) and labels.dim() == 1 and logits.dim() == 2 and labels.numel() == logits.numel():
        labels = labels.view_as(logits)
    # mask: valid labels are 0/1
    mask = (labels != -1).float()
    # replace -1 with 0 to avoid nan in BCE; masked out anyway
    labels_clamped = labels.clone()
    labels_clamped[labels_clamped == -1] = 0
    labels_float = labels_clamped.float()
    smooth = max(0.0, min(0.49, float(label_smoothing or 0.0)))
    if smooth > 0.0:
        targets = labels_float * (1.0 - smooth) + (1.0 - labels_float) * smooth
    else:
        targets = labels_float
    sample_weight = (
        labels_float * float(positive_loss_weight or 1.0)
        + (1.0 - labels_float) * float(negative_loss_weight or 1.0)
    )
    loss_type = str(loss_type or "bce").strip().lower()
    if loss_type in {"asl", "asymmetric", "asymmetric_loss"}:
        prob_pos = torch.sigmoid(logits)
        prob_neg = 1.0 - prob_pos
        if float(asl_clip) > 0.0:
            prob_neg = (prob_neg + float(asl_clip)).clamp(max=1.0)
        eps = 1e-8
        loss_mat = targets * torch.log(prob_pos.clamp(min=eps))
        if bool(asl_use_pos_weight) and pos_weight is not None:
            loss_mat = loss_mat * pos_weight.to(logits.device).view(1, -1)
        loss_mat = loss_mat + (1.0 - targets) * torch.log(prob_neg.clamp(min=eps))
        if float(asl_gamma_neg) > 0.0 or float(asl_gamma_pos) > 0.0:
            pt = prob_pos * labels_float + prob_neg * (1.0 - labels_float)
            gamma = float(asl_gamma_pos) * labels_float + float(asl_gamma_neg) * (1.0 - labels_float)
            loss_mat = loss_mat * torch.pow((1.0 - pt).clamp(min=0.0), gamma)
        loss_mat = -loss_mat
    elif loss_type in {"focal", "focal_bce", "sigmoid_focal"}:
        if pos_weight is not None:
            pos_weight = pos_weight.to(logits.device).view(1, -1)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
            pos_weight=pos_weight,
        )
        prob = torch.sigmoid(logits)
        pt = prob * labels_float + (1.0 - prob) * (1.0 - labels_float)
        loss_mat = bce * torch.pow((1.0 - pt).clamp(min=0.0), float(focal_gamma))
        if float(focal_alpha) >= 0.0:
            alpha_t = float(focal_alpha) * labels_float + (1.0 - float(focal_alpha)) * (1.0 - labels_float)
            loss_mat = alpha_t * loss_mat
    else:
        if pos_weight is not None:
            pos_weight = pos_weight.to(logits.device).view(1, -1)
        loss_mat = torch.nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
            pos_weight=pos_weight,
        )
    loss_mat = loss_mat * sample_weight.to(device=logits.device, dtype=loss_mat.dtype)
    if task_balanced and logits.dim() == 2:
        per_task_valid = mask.sum(dim=0)
        per_task_loss = (loss_mat * mask).sum(dim=0) / per_task_valid.clamp(min=1.0)
        valid_tasks = per_task_valid > 0
        loss = per_task_loss[valid_tasks].mean() if valid_tasks.any() else torch.tensor(0.0, device=logits.device)
    else:
        loss = (loss_mat * mask).sum() / (mask.sum() + 1e-8)
    return loss, mask


def _compute_multitask_label_stats(train_loader, num_tasks: int) -> Tuple[torch.Tensor, torch.Tensor]:
    pos = torch.zeros(int(num_tasks), dtype=torch.float64)
    neg = torch.zeros(int(num_tasks), dtype=torch.float64)
    for batch in train_loader:
        y = getattr(batch, "y", None)
        if y is None:
            continue
        y = torch.as_tensor(y).detach().cpu().float()
        if y.dim() == 1 and y.numel() % int(num_tasks) == 0:
            y = y.view(-1, int(num_tasks))
        elif y.dim() > 2:
            y = y.view(-1, int(num_tasks))
        valid = y != -1
        pos += ((y == 1) & valid).sum(dim=0).double()
        neg += ((y == 0) & valid).sum(dim=0).double()
    return pos, neg


def _compute_multitask_pos_weight(train_loader, num_tasks: int, device: torch.device, cap: float = 20.0) -> torch.Tensor:
    pos, neg = _compute_multitask_label_stats(train_loader, num_tasks)
    # Smooth to avoid exploding weights for ultra-rare MUV tasks.
    weights = (neg + 1.0) / (pos + 1.0)
    weights = torch.clamp(weights, min=1.0, max=float(cap))
    return weights.float().to(device)


def _initialize_multitask_output_bias(
    model: torch.nn.Module,
    train_loader,
    num_tasks: int,
    device: torch.device,
    smoothing: float = 1.0,
    clip: float = 5.0,
) -> Tuple[int, torch.Tensor]:
    """Initialize multi-label classifier biases from training-set class priors."""
    pos, neg = _compute_multitask_label_stats(train_loader, num_tasks)
    smooth = max(float(smoothing), 1e-8)
    bias = torch.log((pos + smooth) / (neg + smooth))
    if clip is not None and float(clip) > 0:
        bias = torch.clamp(bias, min=-float(clip), max=float(clip))
    bias = bias.float().to(device)

    modules = []
    for attr in (
        "layer_classifiers",
        "raw_layer_classifiers",
        "text_layer_classifiers",
    ):
        value = getattr(model, attr, None)
        if value is not None:
            modules.extend(list(value))
    desc_head = getattr(model, "descriptor_fusion_head", None)
    if desc_head is not None:
        modules.append(desc_head)

    initialized = 0
    with torch.no_grad():
        for module in modules:
            if isinstance(module, torch.nn.Linear) and module.bias is not None and module.bias.numel() == int(num_tasks):
                module.bias.copy_(bias)
                initialized += 1
    return initialized, bias.detach().cpu()


def _descriptor_fusion_requested(cfg: Dict[str, Any]) -> bool:
    return bool(
        _safe_get(cfg, "enable_descriptor_fusion_branch", False)
        or _safe_get(cfg, "model_args.enable_descriptor_fusion_branch", False)
    )


def _build_descriptor_fusion_features(dataset: str, train_loader, cfg: Dict[str, Any]) -> Optional[torch.Tensor]:
    if not _descriptor_fusion_requested(cfg):
        return None
    try:
        from rdkit import Chem
        from rdkit import RDLogger
        from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator
        RDLogger.DisableLog("rdApp.*")
    except Exception as exc:
        print(f"[WARN] Descriptor/fingerprint features disabled: RDKit import failed: {exc}")
        return None

    model_args = cfg.get("model_args", {}) if isinstance(cfg.get("model_args", {}), dict) else {}
    include_fp = bool(
        _safe_get(cfg, "descriptor_fusion_include_fingerprint", model_args.get("descriptor_fusion_include_fingerprint", False))
    )
    include_fragments = bool(
        _safe_get(cfg, "descriptor_fusion_include_fragments", model_args.get("descriptor_fusion_include_fragments", False))
    )
    fragment_log1p = bool(
        _safe_get(cfg, "descriptor_fragment_log1p", model_args.get("descriptor_fragment_log1p", False))
    )
    fragment_min_train_count = int(
        _safe_get(cfg, "descriptor_fragment_min_train_count", model_args.get("descriptor_fragment_min_train_count", 0)) or 0
    )
    fp_bits = int(
        _safe_get(cfg, "descriptor_fingerprint_n_bits", model_args.get("descriptor_fingerprint_n_bits", 256)) or 256
    )
    fp_radius = int(
        _safe_get(cfg, "descriptor_fingerprint_radius", model_args.get("descriptor_fingerprint_radius", 2)) or 2
    )
    if fp_bits <= 0:
        include_fp = False
        fp_bits = 0

    fragment_fns = [
        (name, fn)
        for name, fn in getattr(Descriptors, "descList", [])
        if str(name).startswith("fr_")
    ] if include_fragments else []
    feature_dim = len(DESCRIPTOR_AUX_NAMES) + (fp_bits if include_fp else 0) + len(fragment_fns)
    fragment_start = len(DESCRIPTOR_AUX_NAMES) + (fp_bits if include_fp else 0)
    fragment_end = fragment_start + len(fragment_fns)
    fp_generator = rdFingerprintGenerator.GetMorganGenerator(radius=fp_radius, fpSize=fp_bits) if include_fp else None

    processed_dir = os.path.join(_ROOT_DIR, "data", f"processed_{dataset}")
    csv_path = os.path.join(processed_dir, f"{dataset}_cleaned_for_text.csv")
    if not os.path.exists(csv_path):
        csv_path = os.path.join(_ROOT_DIR, f"{dataset}.csv")
    if not os.path.exists(csv_path):
        print(f"[WARN] Descriptor/fingerprint features disabled: missing SMILES CSV for {dataset}")
        return None

    smiles_list = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        smiles_col = "smiles" if "smiles" in fieldnames else ("mol" if "mol" in fieldnames else None)
        if smiles_col is None:
            print(f"[WARN] Descriptor/fingerprint features disabled: no smiles-like column in {csv_path}")
            return None
        for row in reader:
            smiles_list.append(str(row.get(smiles_col, "")).strip())

    values = []
    invalid = 0
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            invalid += 1
            values.append([0.0] * feature_dim)
            continue
        features = [
            float(Descriptors.MolWt(mol)),
            float(Descriptors.MolLogP(mol)),
            float(Descriptors.TPSA(mol)),
            float(Descriptors.NumHDonors(mol)),
            float(Descriptors.NumHAcceptors(mol)),
            float(Descriptors.NumRotatableBonds(mol)),
            float(Descriptors.RingCount(mol)),
            float(Descriptors.HeavyAtomCount(mol)),
            float(rdMolDescriptors.CalcFractionCSP3(mol)),
            float(Descriptors.NumAromaticRings(mol)),
        ]
        if include_fp:
            fp = fp_generator.GetFingerprint(mol)
            features.extend(float(bit) for bit in fp)
        for _, fn in fragment_fns:
            try:
                features.append(float(fn(mol)))
            except Exception:
                features.append(0.0)
        values.append(features)

    desc = np.asarray(values, dtype=np.float32)
    desc = np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)
    if include_fragments and fragment_log1p and fragment_end > fragment_start:
        desc[:, fragment_start:fragment_end] = np.log1p(np.maximum(desc[:, fragment_start:fragment_end], 0.0))

    train_ids = [i for i in _collect_loader_graph_ids(train_loader) if 0 <= i < desc.shape[0]]
    train_desc = desc[train_ids] if train_ids else desc
    dropped_fragments = 0
    if include_fragments and fragment_min_train_count > 0 and fragment_end > fragment_start:
        fragment_counts = (train_desc[:, fragment_start:fragment_end] > 1e-8).sum(axis=0)
        keep_mask = np.ones(desc.shape[1], dtype=bool)
        fragment_keep = fragment_counts >= int(fragment_min_train_count)
        keep_mask[fragment_start:fragment_end] = fragment_keep
        dropped_fragments = int((~fragment_keep).sum())
        desc = desc[:, keep_mask]
        train_desc = train_desc[:, keep_mask]

    mean = train_desc.mean(axis=0, keepdims=True)
    std = train_desc.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    desc = (desc - mean) / std
    targets = torch.tensor(desc, dtype=torch.float32)
    print(
        f"[INFO] Descriptor/fingerprint fusion enabled: n={targets.shape[0]}, dim={targets.shape[1]}, "
        f"fingerprint={include_fp}, fp_bits={fp_bits if include_fp else 0}, "
        f"fragments={len(fragment_fns) - dropped_fragments}/{len(fragment_fns)}, "
        f"train_ids={len(train_ids)}, invalid_smiles={invalid}"
    )
    return targets


def _compute_pairwise_auc_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Batch-local pairwise ranking loss for sparse multilabel ROC-AUC.

    MUV has only a few positives per task. BCE learns calibration, while this
    term directly encourages positive examples to rank above negatives whenever
    both are present in a batch.
    """
    if labels is None:
        return torch.tensor(0.0, device=logits.device)
    labels = _ensure_labels_2d(labels, logits)
    if labels.dim() != 2 or logits.dim() != 2:
        return torch.tensor(0.0, device=logits.device)

    losses = []
    task_count = min(int(labels.size(1)), int(logits.size(1)))
    for task_idx in range(task_count):
        yt = labels[:, task_idx]
        lt = logits[:, task_idx]
        pos = yt == 1
        neg = yt == 0
        if bool(pos.any()) and bool(neg.any()):
            diff = lt[pos].view(-1, 1) - lt[neg].view(1, -1)
            losses.append(torch.nn.functional.softplus(-diff).mean())
    if not losses:
        return torch.tensor(0.0, device=logits.device)
    return torch.stack(losses).mean()


def _maybe_apply_positive_sampler(train_loader, common: Dict[str, Any], run_idx: int):
    sample_weight = float(common.get("positive_sample_weight", 0.0) or 0.0)
    if sample_weight <= 1.0:
        return train_loader

    dataset = getattr(train_loader, "dataset", None)
    if dataset is None:
        return train_loader

    mode = str(common.get("positive_sample_mode", "any_pos") or "any_pos").strip().lower()
    weights = []
    pos_samples = 0
    for data in dataset:
        y = getattr(data, "y", None)
        if y is None:
            weights.append(1.0)
            continue
        y = torch.as_tensor(y).float().view(-1)
        pos_count = int((y == 1).sum().item())
        if pos_count > 0:
            pos_samples += 1
        if mode in {"count", "pos_count", "label_count"}:
            weights.append(1.0 + (sample_weight - 1.0) * float(pos_count))
        else:
            weights.append(float(sample_weight) if pos_count > 0 else 1.0)

    if not weights or pos_samples == 0:
        return train_loader

    multiplier = float(common.get("sampler_num_samples_multiplier", 1.0) or 1.0)
    num_samples = max(1, int(round(len(weights) * max(multiplier, 0.1))))
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=num_samples,
        replacement=True,
    )
    loader_cls = type(train_loader)
    if run_idx == 0:
        pos_rate = 100.0 * float(pos_samples) / float(max(1, len(weights)))
        print(
            "[INFO] Positive sampler enabled: "
            f"mode={mode}, positive_sample_weight={sample_weight:.1f}, "
            f"positive_samples={pos_samples}/{len(weights)} ({pos_rate:.2f}%), "
            f"num_samples_per_epoch={num_samples}"
        )
    return loader_cls(
        dataset,
        batch_size=int(common.get("batch_size", getattr(train_loader, "batch_size", 128)) or 128),
        sampler=sampler,
        num_workers=int(common.get("num_workers", 0) or 0),
    )


def _update_ema_model(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        model_state = model.state_dict()
        ema_state = ema_model.state_dict()
        for name, ema_value in ema_state.items():
            model_value = model_state.get(name, None)
            if model_value is None:
                continue
            model_value = model_value.detach().to(device=ema_value.device)
            if torch.is_floating_point(ema_value):
                ema_value.mul_(float(decay)).add_(model_value, alpha=1.0 - float(decay))
            else:
                ema_value.copy_(model_value)


def _safe_name_part(value: Optional[str]) -> str:
    if value is None:
        return ""
    chars = []
    for ch in str(value).strip():
        chars.append(ch if (ch.isalnum() or ch in {"-", "_"}) else "_")
    return "".join(chars).strip("_")



def _ensure_labels_2d(labels: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Ensure labels has same shape as logits for multitask BCE/metrics.

    Some pipelines flatten labels to [B*T]. If logits is [B, T] and numel matches,
    reshape labels back to [B, T].
    """
    if labels is None:
        return labels
    if torch.is_tensor(labels) and labels.dim() == 1 and logits.dim() == 2 and labels.numel() == logits.numel():
        return labels.view_as(logits)
    return labels

def _compute_multilabel_auc(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, Dict[int, float]]:
    # Robustness: some pipelines flatten y_true to 1D

    if y_true.ndim == 1 and y_score.ndim == 2 and y_true.size == y_score.size:

        y_true = y_true.reshape(y_score.shape)

    T = y_true.shape[1]
    per_task = {}
    aucs = []
    for t in range(T):
        yt = y_true[:, t]
        ys = y_score[:, t]
        m = (yt != -1) & np.isfinite(yt)
        yt = yt[m]
        ys = ys[m]
        if yt.size == 0:
            continue
        if np.unique(yt).size < 2:
            continue
        try:
            auc = roc_auc_score(yt, ys)
        except Exception:
            continue
        per_task[t] = float(auc)
        aucs.append(float(auc))
    mean_auc = float(np.mean(aucs)) if len(aucs) > 0 else float("nan")
    return mean_auc, per_task




def _resolve_graph_feat_type(gnn_type: str) -> str:
    g = str(gnn_type or '').lower().strip()
    return 'molmcl_super_rich' if g.startswith('molmcl') else 'simple'

def _display_resolved_split_strategy(requested_split, dataset: str, task_type: str):
    req = str(requested_split or 'auto').strip().lower()
    if req and req != 'auto':
        return req
    t = str(task_type or '').strip().lower()
    if t in {'multitask', 'multilabel_classification'}:
        return 'multilabel_iterative (default, 80/10/10)'
    if t == 'regression':
        return 'random (paper-style 80/10/10)'
    return 'random stratified (80/10/10)'

def _build_common(args: argparse.Namespace) -> Dict[str, Any]:
    config_path = args.config_file if args.config_file else args.config
    cfg = _load_yaml_config(config_path)

    if args.ablation_mode is not None:
        cfg.setdefault("ablation", {})["mode"] = str(args.ablation_mode)
    if args.concat_fusion_ablation:
        cfg.setdefault("model_args", {})["concat_fusion_ablation"] = True

    dataset_cfg = _safe_get(cfg, "dataset_name", None) or _safe_get(cfg, "data.dataset", None)
    text_model_cfg = _safe_get(cfg, "text_model_type", None) or _safe_get(cfg, "model_args.text_model_type", None)

    dataset = _pick(args.dataset, dataset_cfg, None)
    text_model = _pick(args.text_model, text_model_cfg, "scibert")

    if dataset is None:
        raise ValueError("Dataset name is required. Use --dataset or set dataset_name in config.yaml.")

    dataset = str(dataset).lower()
    text_model = str(text_model).lower()

    batch_size = _pick(args.batch_size, _safe_get(cfg, "batch_size", None), 128)
    lr = _pick(args.lr, _safe_get(cfg, "lr", None), 8e-5)
    weight_decay = _pick(args.weight_decay, _safe_get(cfg, "weight_decay", None), 1e-4)
    num_epochs = _pick(args.epochs, _safe_get(cfg, "num_epochs", None) or _safe_get(cfg, "epochs", None), 30)
    patience_epoch = _pick(args.patience_epoch, _safe_get(cfg, "patience_epoch", None), 0)
    cosine_Tmax = _pick(args.cosine_Tmax, _safe_get(cfg, "cosine_Tmax", None), 50)
    threshold_merge = _pick(args.threshold_merge, _safe_get(cfg, "threshold_merge", None), 0.5)

    lambda_pred = _pick(args.lambda_pred, _safe_get(cfg, "prediction_loss_weight", None), 0.9)
    lambda_align = _pick(args.lambda_align, _safe_get(cfg, "alignment_loss_weight", None), 0.9)
    lambda_proto = _pick(args.lambda_proto, _safe_get(cfg, "contrastive_loss_weight", None), 0.9)
    pred_only_epochs = int(_pick(args.pred_only_epochs, _safe_get(cfg, "pred_only_epochs", None), _safe_get(cfg, "train.pred_only_epochs", None), 0) or 0)
    warmup_epochs = int(_pick(args.warmup_epochs, _safe_get(cfg, "warmup_epochs", None), _safe_get(cfg, "train.warmup_epochs", None), 0) or 0)
    use_pos_weight = bool(_safe_get(cfg, "multitask.use_pos_weight", False))
    if args.use_pos_weight:
        use_pos_weight = True
    if args.disable_pos_weight:
        use_pos_weight = False
    init_task_bias_from_train = bool(_safe_get(cfg, "multitask.init_task_bias_from_train", False))
    if args.init_task_bias_from_train:
        init_task_bias_from_train = True
    task_bias_smoothing = float(_pick(args.task_bias_smoothing, _safe_get(cfg, "multitask.task_bias_smoothing", None), 1.0))
    task_bias_clip = float(_pick(args.task_bias_clip, _safe_get(cfg, "multitask.task_bias_clip", None), 5.0))
    task_balanced_bce = bool(_safe_get(cfg, "multitask.task_balanced_bce", False))
    if args.task_balanced_bce:
        task_balanced_bce = True
    if args.disable_task_balanced_bce:
        task_balanced_bce = False
    pos_weight_cap = float(_pick(args.pos_weight_cap, _safe_get(cfg, "multitask.pos_weight_cap", None), 20.0))
    positive_sample_weight = float(_pick(args.positive_sample_weight, _safe_get(cfg, "multitask.positive_sample_weight", None), 0.0) or 0.0)
    positive_sample_mode = str(_pick(args.positive_sample_mode, _safe_get(cfg, "multitask.positive_sample_mode", None), "any_pos") or "any_pos")
    sampler_num_samples_multiplier = float(_safe_get(cfg, "multitask.sampler_num_samples_multiplier", 1.0) or 1.0)
    ranking_loss_weight = float(_pick(args.ranking_loss_weight, _safe_get(cfg, "multitask.ranking_loss_weight", None), 0.0) or 0.0)
    label_smoothing = float(_pick(args.label_smoothing, _safe_get(cfg, "multitask.label_smoothing", None), 0.0) or 0.0)
    negative_loss_weight = float(_pick(args.negative_loss_weight, _safe_get(cfg, "multitask.negative_loss_weight", None), 1.0) or 1.0)
    positive_loss_weight = float(_pick(args.positive_loss_weight, _safe_get(cfg, "multitask.positive_loss_weight", None), 1.0) or 1.0)
    multitask_loss_type = str(_safe_get(cfg, "multitask.loss_type", "bce") or "bce").strip().lower()
    asl_gamma_neg = float(_safe_get(cfg, "multitask.asl_gamma_neg", 4.0) or 4.0)
    asl_gamma_pos = float(_safe_get(cfg, "multitask.asl_gamma_pos", 0.0) or 0.0)
    asl_clip = float(_safe_get(cfg, "multitask.asl_clip", 0.05) or 0.0)
    asl_use_pos_weight = bool(_safe_get(cfg, "multitask.asl_use_pos_weight", False))
    focal_gamma = float(_safe_get(cfg, "multitask.focal_gamma", 2.0) or 2.0)
    focal_alpha = float(_safe_get(cfg, "multitask.focal_alpha", -1.0))
    enable_weight_ema = bool(_safe_get(cfg, "enable_weight_ema", _safe_get(cfg, "train.enable_weight_ema", False)))
    ema_decay = float(_safe_get(cfg, "ema_decay", _safe_get(cfg, "train.ema_decay", 0.995)) or 0.995)
    ema_start_epoch = int(_safe_get(cfg, "ema_start_epoch", _safe_get(cfg, "train.ema_start_epoch", 1)) or 1)

    device = _resolve_device(_pick(args.device, _safe_get(cfg, "device", None), "cuda"))

    model_cfg = _safe_get(cfg, "model_args", {}) if isinstance(_safe_get(cfg, "model_args", {}), dict) else {}
    data_cfg = _safe_get(cfg, "data", {}) if isinstance(_safe_get(cfg, "data", {}), dict) else {}
    num_workers = int(_safe_get(cfg, "data.num_workers", 4))
    ablation_mode = _get_ablation_mode(cfg)
    if ablation_mode != 'full':
        print(f"[INFO] Ablation mode: {ablation_mode}")

    loss_weights = {"pred": float(lambda_pred), "align": float(lambda_align), "proto": float(lambda_proto)}
    if ablation_mode in {"graph_only", "text_only"}:
        loss_weights["align"] = 0.0
        loss_weights["proto"] = 0.0

    gnn_type = str(_pick(args.gnn_type, model_cfg.get("gnn_type", None), "gin")).lower()
    model_cfg = dict(model_cfg)
    model_cfg["gnn_type"] = gnn_type
    model_cfg["text_model_type"] = text_model
    if isinstance(cfg, dict):
        cfg["model_args"] = model_cfg
    cfg_gnn_hidden_dims = model_cfg.get("gnn_hidden_dims", None)
    if isinstance(cfg_gnn_hidden_dims, (list, tuple)) and len(cfg_gnn_hidden_dims) > 0:
        cfg_gnn_hidden_dims = tuple(int(x) for x in cfg_gnn_hidden_dims)
        inferred_gnn_layers = len(cfg_gnn_hidden_dims)
        inferred_hidden_dim = int(cfg_gnn_hidden_dims[-1])
    else:
        cfg_gnn_hidden_dims = None
        inferred_gnn_layers = None
        inferred_hidden_dim = None
    gnn_layers = _pick(args.gnn_layers, model_cfg.get("gnn_layers", None), inferred_gnn_layers, 4)
    hidden_dim = _pick(args.hidden_dim, model_cfg.get("hidden_dim", None), inferred_hidden_dim, 256)
    dropout = _pick(args.dropout, model_cfg.get("dropout", None), 0.1)

    num_proto_per_class = _pick(args.num_proto_per_class, model_cfg.get("num_proto_per_class", None), model_cfg.get("num_prototypes_per_class", None), 5)
    proto_top_k = _pick(args.proto_top_k, model_cfg.get("proto_top_k", None), 5)
    cross_modal_update_scale = _pick(args.cross_modal_update_scale, model_cfg.get("cross_modal_update_scale", None), 1.0)

    num_heads = _pick(args.attention_heads, model_cfg.get("attention_heads", None), model_cfg.get("num_heads", None))
    if num_heads is None:
        num_heads = int(model_cfg.get("attention_heads", 4) or 4)

    if args.enable_cross_attention:
        enable_cross_attention = True
    elif args.disable_cross_attention:
        enable_cross_attention = False
    else:
        enable_cross_attention = bool(model_cfg.get("enable_cross_attention", True))

    # Respect config flags (these were hard-coded before)
    enable_proto_merging = bool(model_cfg.get("enable_proto_merging", True))
    enable_modal_proto_alignment = bool(model_cfg.get("enable_modal_proto_alignment", True))

    # Inter-class contrastive should be on when lambda_proto>0 unless explicitly disabled in config
    if "enable_inter_class_contrastive" in model_cfg:
        enable_inter_class_contrastive = bool(model_cfg.get("enable_inter_class_contrastive"))
    else:
        enable_inter_class_contrastive = bool(lambda_proto and float(lambda_proto) > 0)

    resolved_graph_feat_type = _resolve_graph_feat_type(gnn_type)
    data_cfg = dict(data_cfg)
    data_cfg['graph_feat_type'] = resolved_graph_feat_type
    if isinstance(cfg.get('data', None), dict):
        cfg['data']['graph_feat_type'] = resolved_graph_feat_type
    else:
        cfg['data'] = {'graph_feat_type': resolved_graph_feat_type}

    common = dict(
        cfg=cfg,
        config_path=config_path,
        dataset=dataset,
        text_model=text_model,
        batch_size=int(batch_size),
        lr=float(lr),
        weight_decay=float(weight_decay),
        num_epochs=int(num_epochs),
        patience_epoch=int(patience_epoch),
        cosine_Tmax=int(cosine_Tmax),
        threshold_merge=float(threshold_merge),
        loss_weights=loss_weights,
        pred_only_epochs=pred_only_epochs,
        warmup_epochs=warmup_epochs,
        use_pos_weight=use_pos_weight,
        init_task_bias_from_train=init_task_bias_from_train,
        task_bias_smoothing=task_bias_smoothing,
        task_bias_clip=task_bias_clip,
        task_balanced_bce=task_balanced_bce,
        pos_weight_cap=pos_weight_cap,
        positive_sample_weight=positive_sample_weight,
        positive_sample_mode=positive_sample_mode,
        sampler_num_samples_multiplier=sampler_num_samples_multiplier,
        ranking_loss_weight=ranking_loss_weight,
        label_smoothing=label_smoothing,
        negative_loss_weight=negative_loss_weight,
        positive_loss_weight=positive_loss_weight,
        multitask_loss_type=multitask_loss_type,
        asl_gamma_neg=asl_gamma_neg,
        asl_gamma_pos=asl_gamma_pos,
        asl_clip=asl_clip,
        asl_use_pos_weight=asl_use_pos_weight,
        focal_gamma=focal_gamma,
        focal_alpha=focal_alpha,
        enable_weight_ema=enable_weight_ema,
        ema_decay=ema_decay,
        ema_start_epoch=ema_start_epoch,
        run_tag=_safe_name_part(args.run_tag),
        device=device,
        model_cfg=model_cfg,
        data_cfg=data_cfg,
        num_workers=num_workers,
        gnn_type=str(gnn_type),
        gnn_layers=int(gnn_layers),
        hidden_dim=int(hidden_dim),
        gnn_hidden_dims=cfg_gnn_hidden_dims,
        dropout=float(dropout),
        num_proto_per_class=int(num_proto_per_class),
        proto_top_k=int(proto_top_k),
        cross_modal_update_scale=float(cross_modal_update_scale),
        num_heads=int(num_heads),
        enable_cross_attention=bool(enable_cross_attention) if ablation_mode == 'full' else False,
        enable_proto_merging=bool(enable_proto_merging),
        enable_modal_proto_alignment=bool(enable_modal_proto_alignment) if ablation_mode == 'full' else False,
        enable_inter_class_contrastive=bool(enable_inter_class_contrastive) if ablation_mode == 'full' else False,
        ablation_mode=ablation_mode,
        graph_feat_type=resolved_graph_feat_type,
    )
    return common


def _load_data_with_best_effort(common: Dict[str, Any]):
    """Load data using SciBERT multitask loader signature (separate text tensor)."""
    dataset = common["dataset"]
    text_model = common["text_model"]
    batch_size = common["batch_size"]
    device = common["device"]
    cfg = common.get("cfg", {})

    # SciBERT loader returns:
    #   train_loader, valid_loader, test_loader,
    #   train_text, valid_text, test_text,
    #   gnn_input_dim, text_input_dim
    result = load_data(
        dataset_name=dataset,
        batch_size=int(batch_size),
        device=device,
        cfg=cfg,
        text_model_type=text_model,
    )
    split_meta = {}
    if isinstance(result, (tuple, list)) and len(result) >= 9 and isinstance(result[-1], dict):
        split_meta = result[-1]
        result = tuple(result[:-1])
    return result, split_meta


def _run_once(common: Dict[str, Any], run_idx: int, seed: int, runs: int) -> Dict[str, Any]:
    dataset = common["dataset"]
    text_model = common["text_model"]
    lr = common["lr"]
    weight_decay = common["weight_decay"]
    num_epochs = common["num_epochs"]
    patience_epoch = common["patience_epoch"]
    cosine_Tmax = common["cosine_Tmax"]
    threshold_merge = common["threshold_merge"]
    loss_weights = common["loss_weights"]
    pred_only_epochs = int(common.get("pred_only_epochs", 0) or 0)
    warmup_epochs = int(common.get("warmup_epochs", 0) or 0)
    device = common["device"]
    model_cfg = common["model_cfg"]

    _set_seed(seed)

    spec = DATASET_SPECS.get(dataset, None)
    if spec is None:
        raise ValueError(f"Unknown dataset '{dataset}'. Please add it to DATASET_SPECS in main.py.")

    task_type = spec["task"]
    if task_type == "multilabel_classification":
        output_dim = int(spec["num_tasks"])
        model_task_type = "multilabel_classification"
    else:
        output_dim = int(spec.get("num_classes", 2))
        model_task_type = "classification"

    # For large multi-task benchmarks (e.g., ToxCast 617 tasks), computing full ROC-AUC every epoch is very slow.
    # Multi version typically evaluates AUC less frequently. Default: every 10 epochs when output_dim > 100.
    val_auc_interval = 1  # Force compute ROC-AUC every epoch (user request)


    # Prototype merging can cause a long stall around epoch 10 on large-task datasets.
    # We only run merging when merge_epoch is explicitly provided (otherwise: never merge).
    merge_epoch_cfg = model_cfg.get("merge_epoch", None)
    if merge_epoch_cfg is None:
        merge_epoch_cfg = _safe_get(common.get("cfg", {}), "model_args.merge_epoch", None)
    merge_epoch = int(merge_epoch_cfg) if merge_epoch_cfg not in (None, "", False) else None

    if run_idx == 0:
        print("[INFO] Loading/splitting multitask data...", flush=True)
    loaded_data, split_meta = _load_data_with_best_effort(common)
    if run_idx == 0:
        print("[INFO] Data loaders are ready.", flush=True)
    train_loader, valid_loader, test_loader, train_text_embeddings, valid_text_embeddings, test_text_embeddings, gnn_input_dim, text_input_dim = loaded_data
    descriptor_features = _build_descriptor_fusion_features(dataset, train_loader, common.get("cfg", {}))
    if task_type == "multilabel_classification":
        train_loader = _maybe_apply_positive_sampler(train_loader, common, run_idx)
    resolved_split = (
        (split_meta or {}).get("resolved_split_strategy")
        or (split_meta or {}).get("actual_split_strategy")
        or (split_meta or {}).get("split_strategy_resolved")
        or (split_meta or {}).get("split_strategy")
        or _display_resolved_split_strategy(common.get("data_cfg", {}).get("split_strategy", "auto"), dataset, model_task_type)
    )
    if run_idx == 0:
        print(f"[INFO] Data split strategy (resolved): {resolved_split}")


    # Model dims: training uses precomputed text embeddings; support both text_hidden_dim and text_output_dim keys.
    text_hidden_dim = int(
        _safe_get(common.get("cfg", {}), "model_args.text_hidden_dim", None)
        or _safe_get(common.get("cfg", {}), "model_args.text_output_dim", None)
        or model_cfg.get("text_hidden_dim", None)
        or model_cfg.get("text_output_dim", 256)
    )
    gnn_hidden_dims = common.get("gnn_hidden_dims", None)
    if not (isinstance(gnn_hidden_dims, (list, tuple)) and len(gnn_hidden_dims) > 0):
        gnn_hidden_dims = tuple([int(common["hidden_dim"])] * int(common["gnn_layers"]))
    else:
        gnn_hidden_dims = tuple(int(x) for x in gnn_hidden_dims)

    model_args = dict(
        gnn_input_dim=int(gnn_input_dim),
        text_input_dim=int(text_input_dim),
        task_type=model_task_type,
        output_dim=int(output_dim),
        num_classes=int(output_dim),

        gnn_type=str(common["gnn_type"]),
        gnn_hidden_dims=gnn_hidden_dims,
        text_hidden_dim=text_hidden_dim,
        dropout=float(common["dropout"]),

        num_proto_per_class=int(common["num_proto_per_class"]),
        proto_top_k=int(common["proto_top_k"]),
        cross_modal_update_scale=float(common.get("cross_modal_update_scale", 1.0)),
        num_heads=int(common["num_heads"]),
        device=device,

        enable_cross_attention=bool(common["enable_cross_attention"]),
        enable_modal_proto_alignment=bool(common["enable_modal_proto_alignment"]),
        enable_proto_merging=bool(common["enable_proto_merging"]),
        enable_inter_class_contrastive=bool(common["enable_inter_class_contrastive"]),

        # keep original intent: contrastive loss on when lambda_proto>0
        enable_contrastive_loss=bool(loss_weights["proto"] and float(loss_weights["proto"]) > 0),

        interaction_mode=str(model_cfg.get("interaction_mode", "all_layers")),
        ablation_mode=str(common.get("ablation_mode", "full")),
        enable_paper_objectives=False if str(common.get("ablation_mode", "full")) != 'full' else bool(model_cfg.get('enable_paper_objectives', True)),
    )
    if descriptor_features is not None:
        if bool(model_cfg.get("enable_descriptor_fusion_branch", _safe_get(common.get("cfg", {}), "enable_descriptor_fusion_branch", False))):
            model_args["enable_descriptor_fusion_branch"] = True
            model_args["descriptor_fusion_dim"] = int(descriptor_features.shape[1])

    # pass-through extra args (but don't override the key ones above)
    for k, v in model_cfg.items():
        if k not in model_args:
            model_args[k] = v

    if run_idx == 0:
        print("[INFO] Building ProtoGNNDynamicMergingModel...", flush=True)
    model = ProtoGNNDynamicMergingModel(**model_args)
    if run_idx == 0:
        print("[INFO] Moving model to device...", flush=True)
    model = model.to(device)
    if run_idx == 0:
        print("[INFO] Model is ready on device.", flush=True)
    if task_type == "multilabel_classification" and bool(common.get("init_task_bias_from_train", False)):
        initialized_heads, init_bias = _initialize_multitask_output_bias(
            model,
            train_loader,
            int(output_dim),
            device,
            smoothing=float(common.get("task_bias_smoothing", 1.0)),
            clip=float(common.get("task_bias_clip", 5.0)),
        )
        if run_idx == 0:
            print(
                "[INFO] Initialized multitask classifier bias from train priors: "
                f"heads={initialized_heads}, "
                f"smoothing={float(common.get('task_bias_smoothing', 1.0)):.3f}, "
                f"clip={float(common.get('task_bias_clip', 5.0)):.3f}, "
                f"bias_min={float(init_bias.min().item()):.3f}, "
                f"bias_max={float(init_bias.max().item()):.3f}, "
                f"bias_mean={float(init_bias.mean().item()):.3f}"
            )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(cosine_Tmax))
    ema_model = None
    if bool(common.get("enable_weight_ema", False)):
        ema_decay = min(max(float(common.get("ema_decay", 0.995)), 0.0), 0.9999)
        ema_model = copy.deepcopy(model).to(device)
        for p in ema_model.parameters():
            p.requires_grad_(False)
        if run_idx == 0:
            print(
                f"[INFO] Weight EMA enabled: decay={ema_decay}, "
                f"start_epoch={int(common.get('ema_start_epoch', 1))}"
            )

    runs_dir = os.path.join(_ROOT_DIR, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    run_tag = common.get("run_tag", "")
    tag_suffix = f"_{run_tag}" if run_tag else ""
    ckpt_path = os.path.join(runs_dir, f"best_{dataset}_{text_model}{tag_suffix}_run{run_idx+1}.pt")

    pos_weight = None
    if task_type == "multilabel_classification" and bool(common.get("use_pos_weight", False)):
        pos_weight = _compute_multitask_pos_weight(
            train_loader,
            num_tasks=int(output_dim),
            device=device,
            cap=float(common.get("pos_weight_cap", 20.0)),
        )
        if run_idx == 0:
            print(
                "[INFO] Multitask pos_weight enabled: "
                f"min={float(pos_weight.min().item()):.3f}, "
                f"max={float(pos_weight.max().item()):.3f}, "
                f"mean={float(pos_weight.mean().item()):.3f}"
            )
    if run_idx == 0 and task_type == "multilabel_classification":
        print(f"[INFO] task_balanced_bce={bool(common.get('task_balanced_bce', False))}")
        print(
            "[INFO] multitask_loss="
            f"{common.get('multitask_loss_type', 'bce')} "
            f"(asl_gamma_neg={float(common.get('asl_gamma_neg', 4.0))}, "
            f"asl_gamma_pos={float(common.get('asl_gamma_pos', 0.0))}, "
            f"asl_clip={float(common.get('asl_clip', 0.05))}, "
            f"asl_use_pos_weight={bool(common.get('asl_use_pos_weight', False))})"
        )
        print(
            "[INFO] robust_multilabel_loss: "
            f"label_smoothing={float(common.get('label_smoothing', 0.0)):.4f}, "
            f"negative_loss_weight={float(common.get('negative_loss_weight', 1.0)):.4f}, "
            f"positive_loss_weight={float(common.get('positive_loss_weight', 1.0)):.4f}"
        )
        print(f"[INFO] ranking_loss_weight={float(common.get('ranking_loss_weight', 0.0)):.4f}")
    best_val_auc = -1.0
    epochs_no_improve = 0

    for epoch in range(int(num_epochs)):
        if run_idx == 0:
            print(
                f"[Run {run_idx+1:02d}/{runs:02d} | Epoch {epoch+1:03d}/{int(num_epochs):03d}] start",
                flush=True,
            )
        if epoch < pred_only_epochs:
            eff_align_w = 0.0
            eff_proto_w = 0.0
        else:
            if warmup_epochs > 0:
                warm = min(1.0, float(epoch - pred_only_epochs + 1) / float(warmup_epochs))
            else:
                warm = 1.0
            eff_align_w = float(loss_weights["align"]) * warm
            eff_proto_w = float(loss_weights["proto"]) * warm

        model.train()
        total_loss = total_pred = total_align = total_proto = total_rank = 0.0
        correct = 0.0
        denom = 0.0

        for batch_idx, batch in enumerate(train_loader, start=1):
            if run_idx == 0 and batch_idx == 1:
                print(
                    f"[Run {run_idx+1:02d}/{runs:02d} | Epoch {epoch+1:03d}/{int(num_epochs):03d}] first_batch",
                    flush=True,
                )
            batch = batch.to(device)
            text_data = _get_text_from_batch(batch, train_text_embeddings, device)
            descriptor_data = _get_descriptor_from_batch(batch, descriptor_features, device)

            optimizer.zero_grad(set_to_none=True)

            try:
                logits, paper_losses = model(batch, text_data, descriptor_data=descriptor_data, return_paper_losses=True)
                align_loss = paper_losses.get("align_loss", torch.tensor(0.0, device=device))
                proto_loss = paper_losses.get("proto_loss", torch.tensor(0.0, device=device))
            except Exception:
                out = model(batch, text_data, descriptor_data=descriptor_data)
                logits = out[0] if isinstance(out, (tuple, list)) else out
                align_loss = torch.tensor(0.0, device=device)
                proto_loss = torch.tensor(0.0, device=device)

            y = batch.y
            if not torch.is_tensor(y):
                y = torch.tensor(y, device=device)


            y = _ensure_labels_2d(y, logits)
            if task_type == "multilabel_classification":
                if y.dim() == 2 and y.size(0) == 1 and logits.size(0) > 1:
                    y = y.view(logits.size(0), -1)

                pred_loss, mask = _bce_with_mask(
                    logits,
                    y,
                    pos_weight=pos_weight,
                    task_balanced=bool(common.get("task_balanced_bce", False)),
                    loss_type=str(common.get("multitask_loss_type", "bce")),
                    asl_gamma_neg=float(common.get("asl_gamma_neg", 4.0)),
                    asl_gamma_pos=float(common.get("asl_gamma_pos", 0.0)),
                    asl_clip=float(common.get("asl_clip", 0.05)),
                    asl_use_pos_weight=bool(common.get("asl_use_pos_weight", False)),
                    focal_gamma=float(common.get("focal_gamma", 2.0)),
                    focal_alpha=float(common.get("focal_alpha", -1.0)),
                    label_smoothing=float(common.get("label_smoothing", 0.0)),
                    negative_loss_weight=float(common.get("negative_loss_weight", 1.0)),
                    positive_loss_weight=float(common.get("positive_loss_weight", 1.0)),
                )
                rank_loss = _compute_pairwise_auc_loss(logits, y)
                with torch.no_grad():
                    probs = torch.sigmoid(logits)
                    pred = (probs > 0.5).float()
                    m = mask.float()
                    denom += float(m.sum().item())
                    correct += float(((pred == _ensure_labels_2d(y, logits).float()) * m).sum().item())
            else:
                if y.dim() > 1:
                    y = y.view(-1)
                y = y.long()
                pred_loss = torch.nn.functional.cross_entropy(logits, y)
                rank_loss = torch.tensor(0.0, device=device)
                with torch.no_grad():
                    pred = logits.argmax(dim=-1)
                    denom += float(y.numel())
                    correct += float((pred == y).sum().item())

            loss = (
                loss_weights["pred"] * pred_loss
                + eff_align_w * align_loss
                + eff_proto_w * proto_loss
                + float(common.get("ranking_loss_weight", 0.0)) * rank_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += float(loss.item())
            total_pred += float(pred_loss.item())
            total_align += float(align_loss.item())
            total_proto += float(proto_loss.item())
            total_rank += float(rank_loss.item())

        scheduler.step()

        micro_acc = (correct / denom) if denom > 0 else float("nan")
        train_loss = total_loss / max(1, len(train_loader))

        # Validation
        eval_model = model
        if ema_model is not None:
            if (epoch + 1) >= int(common.get("ema_start_epoch", 1)):
                _update_ema_model(ema_model, model, float(common.get("ema_decay", 0.995)))
                eval_model = ema_model
            else:
                ema_model.load_state_dict(model.state_dict())
        eval_model.eval()
        val_total_loss = 0.0
        all_logits = []
        all_labels = []

        for batch in valid_loader:
            batch = batch.to(device)
            text_data = _get_text_from_batch(batch, valid_text_embeddings, device)
            descriptor_data = _get_descriptor_from_batch(batch, descriptor_features, device)

            try:
                logits, paper_losses = eval_model(batch, text_data, descriptor_data=descriptor_data, return_paper_losses=True)
                align_loss = paper_losses.get("align_loss", torch.tensor(0.0, device=device))
                proto_loss = paper_losses.get("proto_loss", torch.tensor(0.0, device=device))
            except Exception:
                out = eval_model(batch, text_data, descriptor_data=descriptor_data)
                logits = out[0] if isinstance(out, (tuple, list)) else out
                align_loss = torch.tensor(0.0, device=device)
                proto_loss = torch.tensor(0.0, device=device)

            y = batch.y
            if not torch.is_tensor(y):
                y = torch.tensor(y, device=device)


            y = _ensure_labels_2d(y, logits)
            if task_type == "multilabel_classification":
                if y.dim() == 2 and y.size(0) == 1 and logits.size(0) > 1:
                    y = y.view(logits.size(0), -1)

                pred_loss, _ = _bce_with_mask(
                    logits,
                    y,
                    pos_weight=pos_weight,
                    task_balanced=bool(common.get("task_balanced_bce", False)),
                    loss_type=str(common.get("multitask_loss_type", "bce")),
                    asl_gamma_neg=float(common.get("asl_gamma_neg", 4.0)),
                    asl_gamma_pos=float(common.get("asl_gamma_pos", 0.0)),
                    asl_clip=float(common.get("asl_clip", 0.05)),
                    asl_use_pos_weight=bool(common.get("asl_use_pos_weight", False)),
                    focal_gamma=float(common.get("focal_gamma", 2.0)),
                    focal_alpha=float(common.get("focal_alpha", -1.0)),
                    label_smoothing=float(common.get("label_smoothing", 0.0)),
                    negative_loss_weight=float(common.get("negative_loss_weight", 1.0)),
                    positive_loss_weight=float(common.get("positive_loss_weight", 1.0)),
                )
                val_loss = loss_weights["pred"] * pred_loss + eff_align_w * align_loss + eff_proto_w * proto_loss
                val_total_loss += float(val_loss.item())

                all_logits.append(torch.sigmoid(logits).detach().cpu())
                all_labels.append(y.detach().cpu())
            else:
                if y.dim() > 1:
                    y = y.view(-1)
                y = y.long()
                pred_loss = torch.nn.functional.cross_entropy(logits, y)
                val_loss = loss_weights["pred"] * pred_loss + eff_align_w * align_loss + eff_proto_w * proto_loss
                val_total_loss += float(val_loss.item())

                all_logits.append(torch.softmax(logits, dim=-1)[:, 1].detach().cpu().unsqueeze(1))
                all_labels.append(y.detach().cpu().unsqueeze(1))

        val_loss_avg = val_total_loss / max(1, len(valid_loader))

        # Compute ROC-AUC every epoch (may be slow on very large task counts)
        if task_type == "multilabel_classification":
            y_score = torch.cat(all_logits, dim=0).numpy()
            y_true = torch.cat(all_labels, dim=0).numpy()
            val_auc, _ = _compute_multilabel_auc(y_true, y_score)
        else:
            y_score = torch.cat(all_logits, dim=0).numpy().reshape(-1)
            y_true = torch.cat(all_labels, dim=0).numpy().reshape(-1)
            try:
                val_auc = float(roc_auc_score(y_true, y_score))
            except Exception:
                val_auc = float("nan")

        improved = (not math.isnan(val_auc)) and (val_auc > best_val_auc)
        tag = " (best)" if improved else ""
        print(f"[Run {run_idx+1:02d}/{runs:02d} | Epoch {epoch+1:03d}/{int(num_epochs):03d}] "
              f"train_loss={train_loss:.4f} (pred={total_pred/max(1,len(train_loader)):.4f}, "
              f"align={total_align/max(1,len(train_loader)):.4f}, proto={total_proto/max(1,len(train_loader)):.4f}, "
              f"rank={total_rank/max(1,len(train_loader)):.4f}) "
              f"w_align={eff_align_w:.4f}, w_proto={eff_proto_w:.4f} "
              f"micro_acc={micro_acc:.4f} | val_loss={val_loss_avg:.4f} roc_auc={f'{val_auc:.4f}' if (not math.isnan(val_auc)) else 'nan'}{tag}")

        if improved:
            best_val_auc = float(val_auc)
            epochs_no_improve = 0
            torch.save(eval_model.state_dict(), ckpt_path)
        else:
            epochs_no_improve += 1
            if patience_epoch is not None and int(patience_epoch) > 0 and epochs_no_improve >= int(patience_epoch):
                print(f"[Run {run_idx+1:02d}] [Early Stop] No roc_auc improvement for {int(patience_epoch)} epochs. Stopping.")
                break

        # Prototype merging hook (ONLY when `merge_epoch` is explicitly set)
        if merge_epoch is not None and (epoch + 1) == int(merge_epoch) and bool(getattr(model, "enable_proto_merging", False)):
            print(f"[Run {run_idx+1:02d}] [Merge] epoch={epoch+1} threshold={float(threshold_merge)}")
            try:
                model.merge_prototypes_if_needed(threshold=float(threshold_merge))
            except Exception:
                pass

    # Test using best checkpoint
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"[Run {run_idx+1:02d}] Loaded best checkpoint: {ckpt_path} (best val roc_auc={best_val_auc:.4f})")

        model.eval()
        all_logits = []
        all_labels = []
        for batch in test_loader:
            batch = batch.to(device)
            text_data = _get_text_from_batch(batch, test_text_embeddings, device)
            descriptor_data = _get_descriptor_from_batch(batch, descriptor_features, device)

            try:
                logits, _ = model(batch, text_data, descriptor_data=descriptor_data, return_paper_losses=False)
            except Exception:
                out = model(batch, text_data, descriptor_data=descriptor_data)
                logits = out[0] if isinstance(out, (tuple, list)) else out

            y = batch.y
            if not torch.is_tensor(y):
                y = torch.tensor(y)
            # keep labels on CPU for AUC computation; fix shape if flattened
            y = y.detach().cpu()
            logits_cpu = logits.detach().cpu()

            if task_type == "multilabel_classification":
                # labels may be flattened to [B*T]; reshape to [B, T] to match logits
                y = _ensure_labels_2d(y, logits_cpu)
                if y.dim() == 2 and y.size(0) == 1 and logits_cpu.size(0) > 1:
                    y = y.view(logits_cpu.size(0), -1)
                all_logits.append(torch.sigmoid(logits_cpu))
                all_labels.append(y)
            else:
                if y.dim() > 1:
                    y = y.view(-1)
                y = y.long()
                all_logits.append(torch.softmax(logits_cpu, dim=-1)[:, 1].unsqueeze(1))
                all_labels.append(y.unsqueeze(1))

        if task_type == "multilabel_classification":
            y_score = torch.cat(all_logits, dim=0).numpy()
            y_true = torch.cat(all_labels, dim=0).numpy()
            # defensive reshape if one side flattened
            if y_true.ndim == 1 and y_score.ndim == 2 and y_true.size == y_score.size:
                y_true = y_true.reshape(y_score.shape)
            test_auc, per_task = _compute_multilabel_auc(y_true, y_score)
            return {"test_auc": float(test_auc), "per_task_auc_count": len(per_task)}
        else:
            y_score = torch.cat(all_logits, dim=0).numpy().reshape(-1)
            y_true = torch.cat(all_labels, dim=0).numpy().reshape(-1)
            try:
                test_auc = float(roc_auc_score(y_true, y_score))
            except Exception:
                test_auc = float("nan")
            return {"test_auc": float(test_auc), "per_task_auc_count": 0}

def main():
    args = parse_args()
    common = _build_common(args)
    runs = int(max(1, args.runs))

    print(f"[INFO] Device: {common['device']}")
    print(f"[INFO] Dataset: {common['dataset']} | Text model: {common['text_model']}")
    print(f"[INFO] Graph backbone: {common['gnn_type']}")
    print(f"[INFO] Graph feature type (resolved): {common['graph_feat_type']}")
    if common["cfg"]:
        print(f"[INFO] Loaded config: {os.path.abspath(common['config_path'])}")
    else:
        print(f"[INFO] No config loaded: {os.path.abspath(common['config_path'])}")
    print(f"[INFO] Loading dataset: {common['dataset']}")
    print(f"[INFO] Text embedding model: {common['text_model']}")
    print(f"[INFO] Loss weights: {common['loss_weights']}")

    test_aucs = []
    base_seed = int(args.seed)

    for i in range(runs):
        run_seed = base_seed + i
        print("=" * 60)
        print(f"[RUN] {i+1}/{runs}  seed={run_seed}")
        print("=" * 60)
        res = _run_once(common, run_idx=i, seed=run_seed, runs=runs)
        auc = res["test_auc"]
        test_aucs.append(auc)
        print(f"[RESULT][Run {i+1}] Test roc_auc = {auc:.4f}  ({auc*100:.2f}%)")

    arr = np.array(test_aucs, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0

    print("\n" + "=" * 60)
    print(f"[SUMMARY] {runs}-run Test ROC-AUC: {mean:.4f} ± {std:.4f}")
    print(f"[SUMMARY] {runs}-run Test ROC-AUC (%): {mean*100:.2f} ± {std*100:.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
