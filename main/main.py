# -*- coding: utf-8 -*-
"""MolGRAFT training entry point.

Supports single-task classification and regression with multi-run reporting.
Known multitask datasets are forwarded to ``main/main_multitask.py``. Run this
module from the repository root so config, data, checkpoint, and output paths
resolve consistently.
"""

import os
import sys
import argparse
import copy
import random
import runpy
from pathlib import Path

import numpy as np
import torch
import yaml


# -----------------------------------------------------------------------------
# Make `core/`, `models/`, ... importable even when running `python main/main.py`
# -----------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.readout import VARIANTS, configure_variant

def _filter_kwargs(func, kwargs: dict):
    """Filter kwargs to only those accepted by `func` (signature-safe across forks)."""
    try:
        import inspect
        sig = inspect.signature(func)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return kwargs
        return {k: v for k, v in kwargs.items() if k in params}
    except Exception:
        return kwargs



MULTITASK_DATASETS = {"clintox", "sider", "tox21", "toxcast", "muv"}

REGRESSION_DATASETS = {'esol', 'freesolv', 'lipophilicity'}


def _pick(*vals, default=None):
    for v in vals:
        if v is not None and str(v).strip() != '':
            return v
    return default


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _read_yaml(path: str) -> dict:
    """Read YAML config.

    NOTE: Some config templates in this repo contain a standalone `...` line as a human
    placeholder. YAML treats `...` as an end-of-document marker, which would silently
    drop everything after it. We comment out standalone `...` / `---` lines to keep the
    full config effective.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    fixed_lines = []
    for line in raw.splitlines():
        s = line.strip()
        if s in ("...", "---"):
            indent = line[: len(line) - len(line.lstrip(" "))]
            fixed_lines.append(f"{indent}# {s}")
        else:
            fixed_lines.append(line)

    fixed = "\n".join(fixed_lines)
    return yaml.safe_load(fixed) or {}


def _apply_cli_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Apply optional experiment overrides without editing YAML files."""
    out = copy.deepcopy(cfg)
    model_args = out.setdefault("model_args", {})

    scalar_overrides = {
        "num_epochs": ("num_epochs", int),
        "batch_size": ("batch_size", int),
        "lr": ("lr", float),
        "weight_decay": ("weight_decay", float),
        "prediction_loss_weight": ("prediction_loss_weight", float),
        "alignment_loss_weight": ("alignment_loss_weight", float),
        "contrastive_loss_weight": ("contrastive_loss_weight", float),
        "warmup_epochs": ("warmup_epochs", int),
        "pred_only_epochs": ("pred_only_epochs", int),
        "grad_clip_norm": ("grad_clip_norm", float),
        "smoothl1_beta": ("smoothl1_beta", float),
    }
    for arg_name, (cfg_key, caster) in scalar_overrides.items():
        val = getattr(args, arg_name, None)
        if val is not None:
            out[cfg_key] = caster(val)

    if getattr(args, "regression_loss", None) is not None:
        out["regression_loss"] = str(args.regression_loss).strip().lower()

    model_overrides = {
        "num_proto_per_class": ("num_proto_per_class", int),
        "proto_top_k": ("proto_top_k", int),
        "temperature": ("temperature", float),
        "text_num_layers": ("text_num_layers", int),
        "cross_modal_update_scale": ("cross_modal_update_scale", float),
        "descriptor_fusion_gate_init": ("descriptor_fusion_gate_init", float),
        "descriptor_fusion_scale": ("descriptor_fusion_scale", float),
    }
    for arg_name, (cfg_key, caster) in model_overrides.items():
        val = getattr(args, arg_name, None)
        if val is not None:
            model_args[cfg_key] = caster(val)
            if cfg_key == "num_proto_per_class":
                model_args["num_prototypes"] = caster(val)

    if getattr(args, "ablation_mode", None) is not None:
        out.setdefault("ablation", {})["mode"] = str(args.ablation_mode)

    if getattr(args, "concat_fusion_ablation", False):
        model_args["concat_fusion_ablation"] = True

    if getattr(args, "disable_descriptor_fusion_branch", False):
        out["enable_descriptor_fusion_branch"] = False
        out["enable_descriptor_auxiliary_loss"] = False
        model_args["enable_descriptor_fusion_branch"] = False
        model_args["enable_descriptor_auxiliary_loss"] = False

    return out


def _cfg_bool(cfg: dict, *paths, default: bool = False) -> bool:
    value = _cfg_get(cfg, *paths, default=default)
    if isinstance(value, bool):
        return value
    if value is None:
        return bool(default)
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _safe_name_part(value: str | None) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    keep = []
    for ch in text:
        if ch.isalnum() or ch in {"-", "_"}:
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("_")


def _cfg_get(cfg: dict, *paths, default=None, cast=None):
    """Get nested config value by trying multiple key paths.

    Example:
        lr = _cfg_get(cfg, ["train","lr"], ["optimizer","lr"], ["lr"], default=1e-4, cast=float)
    """
    for path in paths:
        cur = cfg
        ok = True
        for k in path:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                ok = False
                break
        if ok and cur is not None:
            if cast is None:
                return cur
            try:
                return cast(cur)
            except Exception:
                return cur
    return default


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
    from core.audit import complete_graph_ids
    return complete_graph_ids(loader)


def _descriptor_aux_requested(cfg: dict) -> bool:
    return any(
        _cfg_bool(cfg, path, default=False)
        for path in (
            ["enable_descriptor_auxiliary_loss"],
            ["enable_descriptor_fusion_branch"],
            ["train", "enable_descriptor_auxiliary_loss"],
            ["train", "enable_descriptor_fusion_branch"],
            ["model_args", "enable_descriptor_auxiliary_loss"],
            ["model_args", "enable_descriptor_fusion_branch"],
        )
    )


def _build_descriptor_aux_targets(dataset: str, train_loader, cfg: dict):
    """Build normalized RDKit descriptor/fingerprint features for auxiliary/fusion use."""
    if not _descriptor_aux_requested(cfg):
        return None

    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
        from rdkit.Chem import rdFingerprintGenerator
    except Exception as exc:
        raise RuntimeError('Requested descriptors require RDKit') from exc

    import csv

    model_args = cfg.get("model_args", {}) or {}
    include_fp = bool(
        cfg.get(
            "descriptor_fusion_include_fingerprint",
            model_args.get("descriptor_fusion_include_fingerprint", False),
        )
    )
    include_fragments = bool(
        cfg.get(
            "descriptor_fusion_include_fragments",
            model_args.get("descriptor_fusion_include_fragments", False),
        )
    )
    fragment_log1p = bool(
        cfg.get(
            "descriptor_fragment_log1p",
            model_args.get("descriptor_fragment_log1p", False),
        )
    )
    fragment_min_train_count = int(
        cfg.get(
            "descriptor_fragment_min_train_count",
            model_args.get("descriptor_fragment_min_train_count", 0),
        )
        or 0
    )
    fp_bits = int(
        cfg.get(
            "descriptor_fingerprint_n_bits",
            model_args.get("descriptor_fingerprint_n_bits", 256),
        )
        or 256
    )
    fp_radius = int(
        cfg.get(
            "descriptor_fingerprint_radius",
            model_args.get("descriptor_fingerprint_radius", 2),
        )
        or 2
    )
    if fp_bits <= 0:
        include_fp = False
        fp_bits = 0
    fragment_fns = [
        (name, fn)
        for name, fn in getattr(Descriptors, "descList", [])
        if str(name).startswith("fr_")
    ] if include_fragments else []
    feature_dim = len(DESCRIPTOR_AUX_NAMES) + len(fragment_fns) + (fp_bits if include_fp else 0)
    fragment_start = len(DESCRIPTOR_AUX_NAMES) + (fp_bits if include_fp else 0)
    fragment_end = fragment_start + len(fragment_fns)
    fp_generator = (
        rdFingerprintGenerator.GetMorganGenerator(radius=fp_radius, fpSize=fp_bits)
        if include_fp
        else None
    )
    descriptor_names = list(DESCRIPTOR_AUX_NAMES)
    if include_fp:
        descriptor_names.extend([f"Morgan_r{fp_radius}_b{i}" for i in range(fp_bits)])
    if include_fragments:
        descriptor_names.extend([name for name, _ in fragment_fns])

    data_root = _cfg_get(cfg, ["data", "root"], ["data_root"], default=os.path.join(PROJECT_ROOT, "data"))
    data_root = os.path.abspath(os.path.join(PROJECT_ROOT, data_root)) if not os.path.isabs(str(data_root)) else str(data_root)
    csv_path = os.path.join(data_root, f"processed_{dataset}", f"{dataset}_cleaned_for_text.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'Requested descriptors require SMILES CSV: {csv_path}')

    smiles_list = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if "smiles" not in (reader.fieldnames or []):
            raise ValueError(f'Missing smiles column: {csv_path}')
        for row in reader:
            smiles_list.append(str(row.get("smiles", "")).strip())

    values = []
    invalid = 0
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            raise ValueError(f'Invalid descriptor SMILES: {smi!r}')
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
            except Exception as exc:
                raise RuntimeError(f'Descriptor calculation failed for {smi!r}') from exc
        values.append(features)

    desc = np.asarray(values, dtype=np.float32)
    if not np.isfinite(desc).all():
        raise ValueError('Non-finite raw descriptors')
    if include_fragments and fragment_log1p and fragment_end > fragment_start:
        desc[:, fragment_start:fragment_end] = np.log1p(
            np.maximum(desc[:, fragment_start:fragment_end], 0.0)
        )
    train_ids = _collect_loader_graph_ids(train_loader)
    if any(i < 0 or i >= desc.shape[0] for i in train_ids):
        raise ValueError('Training graph_id outside descriptor CSV; refusing normalization')
    for graph, idx in zip(train_loader.dataset, train_ids):
        mol = Chem.MolFromSmiles(smiles_list[idx])
        if mol is None or graph.num_nodes != mol.GetNumAtoms() or graph.edge_index.shape[1] != 2 * mol.GetNumBonds():
            raise ValueError(f'Descriptor graph/SMILES mismatch at graph_id={idx}')
        embedded = getattr(graph, 'smiles', None)
        if isinstance(embedded, str) and Chem.MolToSmiles(Chem.MolFromSmiles(embedded)) != Chem.MolToSmiles(mol):
            raise ValueError(f'Descriptor SMILES mismatch at graph_id={idx}')
    train_desc = desc[train_ids]
    dropped_fragments = 0
    if include_fragments and fragment_min_train_count > 0 and fragment_end > fragment_start:
        fragment_counts = (train_desc[:, fragment_start:fragment_end] > 1e-8).sum(axis=0)
        keep_mask = np.ones(desc.shape[1], dtype=bool)
        fragment_keep = fragment_counts >= int(fragment_min_train_count)
        keep_mask[fragment_start:fragment_end] = fragment_keep
        dropped_fragments = int((~fragment_keep).sum())
        desc = desc[:, keep_mask]
        train_desc = train_desc[:, keep_mask]
        descriptor_names = [name for name, keep in zip(descriptor_names, keep_mask.tolist()) if keep]
    mean = train_desc.mean(axis=0, keepdims=True)
    std = train_desc.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    desc = (desc - mean) / std
    targets = torch.tensor(desc, dtype=torch.float32)
    cfg["_descriptor_aux_names"] = descriptor_names
    cfg['_descriptor_scaler'] = {'mean': mean.tolist(), 'std': std.tolist(),
                                 'names': descriptor_names, 'train_ids': train_ids,
                                 'smiles_csv': csv_path}
    print(
        f"[INFO] Descriptor/fingerprint features enabled: n={targets.shape[0]}, dim={targets.shape[1]}, "
        f"fingerprint={include_fp}, fp_bits={fp_bits if include_fp else 0}, "
        f"fragments={len(fragment_fns) - dropped_fragments}/{len(fragment_fns)}, "
        f"fragment_log1p={fragment_log1p}, fragment_min_train_count={fragment_min_train_count}, "
        f"train_ids={len(train_ids)}, invalid_smiles={invalid}, csv={csv_path}"
    )
    return targets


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



def _get_task_type(cfg: dict) -> str:
    # priority: model_args.task_type
    task_type = (cfg.get("model_args", {}) or {}).get("task_type", None)
    if task_type is None:
        task_type = cfg.get("task_type", None)
    if task_type is None:
        return "classification"
    return str(task_type).lower()


def _should_forward_to_multitask(dataset: str, cfg: dict) -> bool:
    if str(dataset).lower() in MULTITASK_DATASETS:
        return True
    # allow config flag
    if (cfg.get("data", {}) or {}).get("task_type", "").lower() == "multitask":
        return True
    if _get_task_type(cfg) in {"multitask", "multi_task"}:
        return True
    return False


def _call_load_data(dataset: str, cfg: dict, text_model: str, device: torch.device):
    """Supports both legacy and unified loaders."""
    # Prefer unified loader if present
    load_data_fn = None
    try:
        from data_processing.loaddata_unified import load_data as load_data_fn  # type: ignore
    except Exception:
        try:
            from data_processing.loaddata import load_data as load_data_fn  # type: ignore
        except Exception as e:
            raise ImportError(f"Cannot import data loader: {e}")

    # Unified loader signature: (dataset_name, base_config, text_model, device)
    # Legacy loader signature: (dataset_name, batch_size, device, config, text_model_type)
    import inspect

    sig = inspect.signature(load_data_fn)
    params = sig.parameters
    if "batch_size" in params:
        bs = int(_cfg_get(cfg, ['train','batch_size'], ['batch_size'], default=64, cast=int))
        return load_data_fn(dataset, bs, device, cfg, text_model)

    # unified
    return load_data_fn(dataset, cfg, text_model, device)


def _normalize_regression_model_args(model_args: dict, y_train: np.ndarray) -> dict:
    """Ensure regression-required args exist even if config provided them as null/None."""
    out = dict(model_args)
    out["task_type"] = "regression"

    # infer number of targets
    try:
        y_arr = np.asarray(y_train)
        num_targets = int(y_arr.shape[1]) if y_arr.ndim == 2 else 1
    except Exception:
        num_targets = 1

    # required by models/proto_gin_text_model.py for regression
    if out.get("num_targets", None) is None:
        out["num_targets"] = num_targets
    if out.get("num_classes", None) is None:
        # keep compatibility; regression model ignores num_classes but some wrappers expect it
        out["num_classes"] = num_targets
    if out.get("num_prototypes", None) is None:
        out["num_prototypes"] = 50  # safe default

    # value_range: if missing OR explicitly set to null/None, compute from train targets
    try:
        y_min = float(np.min(y_arr))
        y_max = float(np.max(y_arr))
        span = y_max - y_min
        margin = 0.05 * span if span > 1e-12 else 1.0
        vr = (y_min - margin, y_max + margin)
    except Exception:
        vr = (-1.0, 1.0)

    if out.get("value_range", None) is None:
        out["value_range"] = vr
    else:
        # if value_range exists but malformed, fix it
        try:
            v = out["value_range"]
            if not (isinstance(v, (list, tuple)) and len(v) == 2):
                out["value_range"] = vr
        except Exception:
            out["value_range"] = vr

    return out





def _collect_y_from_loader(loader):
    """Try to extract per-sample y from a PyG/torch DataLoader without changing dataloader code.
    Returns numpy array of shape [N] or [N, T], or None if unavailable.
    """
    try:
        import torch
        import numpy as np
    except Exception:
        return None

    ds = getattr(loader, "dataset", None)
    if ds is None:
        return None

    # unwrap torch.utils.data.Subset
    while hasattr(ds, "dataset") and hasattr(ds, "indices") and ds is not getattr(ds, "dataset"):
        try:
            ds = ds.dataset
        except Exception:
            break

    ys = []

    def _get_item(i):
        try:
            return ds[i]
        except Exception:
            return None

    try:
        n = len(ds)
        use_index = True
    except Exception:
        use_index = False
        n = None

    if use_index and n is not None:
        for i in range(n):
            item = _get_item(i)
            if item is None:
                continue
            y = getattr(item, "y", None)
            if y is None:
                continue
            y = torch.as_tensor(y).detach().cpu().float()
            if y.dim() == 0:
                y = y.view(1)
            ys.append(y.view(1, -1))
    else:
        try:
            for item in ds:
                y = getattr(item, "y", None)
                if y is None:
                    continue
                y = torch.as_tensor(y).detach().cpu().float()
                if y.dim() == 0:
                    y = y.view(1)
                ys.append(y.view(1, -1))
        except Exception:
            return None

    if len(ys) == 0:
        return None
    y_mat = torch.cat(ys, dim=0).numpy()
    # squeeze single-target
    if y_mat.shape[1] == 1:
        y_mat = y_mat[:, 0]
    return y_mat




def _resolve_graph_feat_type(gnn_type: str) -> str:
    g = str(gnn_type or '').lower().strip()
    return 'molmcl_super_rich' if g.startswith('molmcl') else 'simple'

def _display_resolved_split_strategy(requested_split, task_type: str):
    req = str(requested_split or 'auto').strip().lower()
    if req and req != 'auto':
        return req
    t = str(task_type or '').strip().lower()
    if t == 'regression':
        return 'random (paper-style 80/10/10)'
    if t in {'multitask', 'multilabel_classification'}:
        return 'random stratified (multilabel proxy, 80/10/10)'
    return 'random stratified (80/10/10)'

def run_once(run_idx: int, seed: int, base_cfg: dict, args: argparse.Namespace):
    from core.engine.trainer import train_one_epoch, init_model_and_optimizer

    # evaluator with regression helpers
    from core.engine.evaluator_auc import (
        validate,
        test_eval,
        validate_regression,
        eval_regression,
    )

    from models.proto_gin_text_model import ProtoGNNDynamicMergingModel

    cfg = copy.deepcopy(base_cfg)

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = str(args.dataset).lower()
    task_type = _get_task_type(cfg)
    ablation_mode = configure_variant(cfg)
    if ablation_mode != 'full':
        print(f"[INFO] Ablation mode: {ablation_mode}")

    cfg_model_args = dict(cfg.get('model_args', {}) or {})
    text_model_cfg = _pick(cfg.get('text_model_type', None), cfg_model_args.get('text_model_type', None), default='scibert')
    effective_text_model = str(_pick(getattr(args, 'text_model', None), text_model_cfg, default='scibert')).lower()
    effective_gnn_type = str(_pick(getattr(args, 'gnn_type', None), cfg_model_args.get('gnn_type', None), default='gin')).lower()
    cfg['text_model_type'] = effective_text_model
    cfg_model_args['gnn_type'] = effective_gnn_type
    cfg_model_args['text_model_type'] = effective_text_model
    cfg['model_args'] = cfg_model_args

    print(f"[INFO] Using text backbone: {effective_text_model}")
    print(f"[INFO] Using graph backbone: {effective_gnn_type}")
    resolved_graph_feat_type = _resolve_graph_feat_type(effective_gnn_type)
    cfg.setdefault('data', {})['graph_feat_type'] = resolved_graph_feat_type
    print(f"[INFO] Graph feature type (resolved): {resolved_graph_feat_type}")

    # Make MolMCL checkpoint portable across machines: prefer config path, then repo-local fallback.
    if effective_gnn_type.startswith('molmcl'):
        ckpt_cfg = str(cfg_model_args.get('molmcl_checkpoint', '') or '').strip()
        repo_fallback = os.path.join(PROJECT_ROOT, 'checkpoint', 'zinc-gnn_best.pt')
        if ckpt_cfg and os.path.exists(ckpt_cfg):
            cfg_model_args['molmcl_checkpoint'] = ckpt_cfg
        elif os.path.exists(repo_fallback):
            cfg_model_args['molmcl_checkpoint'] = repo_fallback
            print(f"[INFO] Using repo-local MolMCL checkpoint: {repo_fallback}")
        elif ckpt_cfg:
            print(f"[WARN] MolMCL checkpoint not found: {ckpt_cfg}")

    # ------------------------
    # load data (unified)
    # ------------------------
    loaded = _call_load_data(dataset, cfg, effective_text_model, device)

    # unified loader returns:
    # (train_loader, valid_loader, test_loader,
    #  train_text_emb, valid_text_emb, test_text_emb,
    #  y_train, y_valid, y_test, extra)
    # legacy loader returns:
    # (train_loader, valid_loader, test_loader,
    #  train_text_emb, valid_text_emb, test_text_emb)

    if not isinstance(loaded, (tuple, list)):
        raise RuntimeError("load_data() must return a tuple")

    if len(loaded) == 6:
        (train_loader, valid_loader, test_loader,
         train_text_emb, valid_text_emb, test_text_emb) = loaded
        y_train = y_valid = y_test = None
        extra = {}
    elif len(loaded) == 8:
        (train_loader, valid_loader, test_loader,
         train_text_emb, valid_text_emb, test_text_emb,
         gnn_input_dim, text_input_dim) = loaded
        y_train = y_valid = y_test = None
        extra = {"gnn_input_dim": gnn_input_dim, "text_input_dim": text_input_dim}
    elif len(loaded) >= 10:
        (train_loader, valid_loader, test_loader,
         train_text_emb, valid_text_emb, test_text_emb,
         y_train, y_valid, y_test, extra) = loaded[:10]
    else:
        raise RuntimeError(f"Unexpected load_data() return length: {len(loaded)}")


    # Auto infer task_type (so one config.yaml works across datasets)
    if dataset in REGRESSION_DATASETS:
        if task_type != 'regression':
            print(f"[INFO] Auto-inferred task_type=regression for dataset '{dataset}'")
        task_type = 'regression'
    elif y_train is not None:
        try:
            _y = np.asarray(y_train)
            # Avoid mis-detecting float labels in classification (e.g., 0.0/1.0).
            if _y.ndim == 1 and np.issubdtype(_y.dtype, np.floating):
                _y2 = _y[np.isfinite(_y)]
                if _y2.size > 0:
                    _uniq = np.unique(_y2)
                    _max_int_gap = float(np.max(np.abs(_uniq - np.round(_uniq)))) if _uniq.size > 0 else 0.0
                    # regression usually has many unique values or non-integer targets
                    if (_uniq.size > 20) or (_max_int_gap > 1e-6):
                        if task_type != 'regression':
                            print('[INFO] Auto-inferred task_type=regression from continuous targets')
                        task_type = 'regression'
        except Exception:
            pass

    extra_dict = extra if isinstance(extra, dict) else {}
    resolved_split = (
        extra_dict.get("resolved_split_strategy")
        or extra_dict.get("actual_split_strategy")
        or extra_dict.get("split_strategy_resolved")
        or extra_dict.get("split_strategy")
        or _display_resolved_split_strategy((cfg.get('data', {}) or {}).get('split_strategy', 'scaffold'), task_type)
    )
    print(f"[INFO] Data split strategy (resolved): {resolved_split}")

    # ------------------------
    # init model
    # ------------------------
    model_args = dict(cfg.get("model_args", {}) or {})
    model_args['gnn_type'] = effective_gnn_type
    model_args['text_model_type'] = effective_text_model

    # Ensure required input dims are passed to the model (some trainer/model variants require them).
    if isinstance(extra, dict):
        if "gnn_input_dim" not in model_args and extra.get("gnn_input_dim") is not None:
            model_args["gnn_input_dim"] = int(extra.get("gnn_input_dim"))
        if "text_input_dim" not in model_args and extra.get("text_input_dim") is not None:
            model_args["text_input_dim"] = int(extra.get("text_input_dim"))
    # fallback: if embeddings are available, infer text_input_dim from them
    if "text_input_dim" not in model_args and train_text_emb is not None:
        try:
            model_args["text_input_dim"] = int(getattr(train_text_emb, 'shape', [None, None])[1])
        except Exception:
            pass


    
    if task_type in {"regression", "reg"}:
        # If dataloader didn't provide y_* explicitly, derive them from loader.dataset
        if y_train is None:
            y_train = _collect_y_from_loader(train_loader)
            y_valid = _collect_y_from_loader(valid_loader)
            y_test  = _collect_y_from_loader(test_loader)

        if y_train is None:
            raise ValueError(
                "Regression task: cannot infer y_train from dataloader. "
                "Your loader must either return y_train/y_valid/y_test, or loader.dataset[i].y must exist."
            )

        # Print stats (for debugging / transparency)
        try:
            import numpy as np
            _ytr = np.asarray(y_train, dtype=float)
            print(f"[INFO] Train y stats: n={len(_ytr)}, min={float(np.min(_ytr)):.4f}, max={float(np.max(_ytr)):.4f}, mean={float(np.mean(_ytr)):.4f}, std={float(np.std(_ytr)):.4f}")
            if y_valid is not None:
                _yv = np.asarray(y_valid, dtype=float)
                print(f"[INFO] Valid y stats: n={len(_yv)}, min={float(np.min(_yv)):.4f}, max={float(np.max(_yv)):.4f}, mean={float(np.mean(_yv)):.4f}, std={float(np.std(_yv)):.4f}")
            if y_test is not None:
                _yt = np.asarray(y_test, dtype=float)
                print(f"[INFO] Test y stats: n={len(_yt)}, min={float(np.min(_yt)):.4f}, max={float(np.max(_yt)):.4f}, mean={float(np.mean(_yt)):.4f}, std={float(np.std(_yt)):.4f}")
        except Exception:
            pass

        if _cfg_bool(cfg, ['regression_target_standardize'], ['train', 'regression_target_standardize'], default=False):
            import numpy as np
            _ytr = np.asarray(y_train, dtype=float).reshape(-1)
            _mean = float(np.mean(_ytr))
            _std = float(np.std(_ytr))
            if _std < 1e-8:
                _std = 1.0
            cfg['_regression_target_standardize'] = True
            cfg['_regression_target_mean'] = _mean
            cfg['_regression_target_std'] = _std
            print(f"[INFO] Regression target standardization enabled: mean={_mean:.6f}, std={_std:.6f}")
        else:
            cfg['_regression_target_standardize'] = False

        if bool(model_args.get("enable_value_aware_regression_prototypes", False)):
            import numpy as np
            _ytr = np.asarray(y_train, dtype=float).reshape(-1)
            _bins = int(model_args.get("num_value_bins", cfg.get("num_value_bins", 5)) or 5)
            _bins = max(2, _bins)
            _qs = np.linspace(0.0, 1.0, _bins + 1)[1:-1]
            _edges = np.quantile(_ytr, _qs).astype(float).tolist()
            cfg["_value_proto_bin_edges"] = _edges
            print(f"[INFO] Value-aware regression prototype bins: bins={_bins}, edges={[_round for _round in _edges]}")

        model_args = _normalize_regression_model_args(model_args, np.asarray(y_train))
    else:
        model_args["task_type"] = "classification"
        # Robust default for binary classification. Many configs accidentally keep num_classes=1.
        try:
            nc = model_args.get("num_classes", None)
            if nc is None:
                model_args["num_classes"] = 2
            else:
                nc = int(nc)
                if nc < 2:
                    print(f"[WARN] Classification task received num_classes={nc}; coercing to 2.")
                    model_args["num_classes"] = 2
                else:
                    model_args["num_classes"] = nc
        except Exception:
            model_args["num_classes"] = 2

    model_args["ablation_mode"] = ablation_mode
    if ablation_mode in {"graph_only", "text_only"}:
        for flags in (cfg, cfg.setdefault('train', {}), cfg.setdefault('model_args', {}), model_args):
            flags['enable_descriptor_fusion_branch'] = False
            flags['enable_descriptor_auxiliary_loss'] = False
        model_args["use_cross_attention"] = False
        model_args["enable_modal_proto_alignment"] = False
        model_args["enable_contrastive_loss"] = False
        model_args["enable_paper_objectives"] = False
        model_args["use_alignment_unified_prototypes"] = False

    descriptor_aux_targets = None
    if model_args.get("task_type") == "regression" and _descriptor_aux_requested(cfg):
        descriptor_aux_targets = _build_descriptor_aux_targets(dataset, train_loader, cfg)
        if descriptor_aux_targets is not None:
            cfg["_descriptor_fusion_targets"] = descriptor_aux_targets
            if bool(model_args.get("enable_descriptor_auxiliary_loss", cfg.get("enable_descriptor_auxiliary_loss", False))):
                model_args["enable_descriptor_auxiliary_loss"] = True
                cfg["enable_descriptor_auxiliary_loss"] = True
            model_args["descriptor_aux_dim"] = int(descriptor_aux_targets.shape[1])
            if bool(model_args.get("enable_descriptor_fusion_branch", cfg.get("enable_descriptor_fusion_branch", False))):
                model_args["enable_descriptor_fusion_branch"] = True
                model_args["descriptor_fusion_dim"] = int(descriptor_aux_targets.shape[1])
        else:
            model_args["enable_descriptor_auxiliary_loss"] = False
            model_args["enable_descriptor_fusion_branch"] = False
            cfg["enable_descriptor_auxiliary_loss"] = False
            cfg["enable_descriptor_fusion_branch"] = False

    # init_model_and_optimizer signature differs across versions; build kwargs and filter by signature
    train_cfg = cfg.get('train', {}) or {}
    lr = float(_cfg_get(cfg, ['train','lr'], ['optimizer','lr'], ['optim','lr'], ['learning_rate'], ['lr'], default=1e-4, cast=float))
    weight_decay = float(_cfg_get(cfg, ['train','weight_decay'], ['optimizer','weight_decay'], ['weight_decay'], default=0.0, cast=float))
    num_epochs = int(_cfg_get(cfg, ['train','epochs'], ['train','num_epochs'], ['epochs'], ['num_epochs'], default=100, cast=int))
    cosine_Tmax = int(_cfg_get(cfg, ['train','cosine_Tmax'], ['scheduler','T_max'], ['scheduler','cosine_Tmax'], ['cosine_Tmax'], default=num_epochs, cast=int))
    _imo_kwargs = dict(
        model_class=ProtoGNNDynamicMergingModel,
        train_loader=train_loader,
        model_args=model_args,
        lr=lr,
        weight_decay=weight_decay,
        cosine_Tmax=cosine_Tmax,
        device=device,
        config=cfg,  # some forks accept 'config'
        cfg=cfg,     # some forks accept 'cfg'
    )
    _imo_kwargs = _filter_kwargs(init_model_and_optimizer, _imo_kwargs)
    model, criterion, optimizer, scheduler = init_model_and_optimizer(**_imo_kwargs)
    from core.engine.trainer import configure_class_weights
    configure_class_weights(criterion, train_loader, device)

    use_weight_ema = _cfg_bool(cfg, ["enable_weight_ema"], ["train", "enable_weight_ema"], default=False)
    ema_decay = float(_cfg_get(cfg, ["ema_decay"], ["train", "ema_decay"], default=0.995, cast=float))
    ema_start_epoch = int(_cfg_get(cfg, ["ema_start_epoch"], ["train", "ema_start_epoch"], default=1, cast=int))
    ema_model = None
    if use_weight_ema:
        ema_decay = min(max(float(ema_decay), 0.0), 0.9999)
        ema_model = copy.deepcopy(model).to(device)
        for p in ema_model.parameters():
            p.requires_grad_(False)
        print(f"[INFO] Weight EMA enabled: decay={ema_decay}, start_epoch={ema_start_epoch}")

    # ------------------------
    # Ablation switch probe (structure) - logging only
    # ------------------------
    try:
        def _ab_get_attr(obj, name, default='(missing)'):
            return getattr(obj, name, default)

        ca_cfg = model_args.get('use_cross_attention', '(default)')
        ca_model = _ab_get_attr(model, 'use_cross_attention')
        concat_active = bool(_ab_get_attr(model, 'concat_fusion_ablation', False))
        ca_effective = bool(ca_model) and not concat_active and ablation_mode == "full"

        up_cfg = model_args.get('use_unified_prototypes', '(default)')
        up_model = _ab_get_attr(model, 'use_unified_prototypes')

        up_align_cfg = model_args.get('use_alignment_unified_prototypes', '(default)')
        up_align_model = _ab_get_attr(model, 'use_alignment_unified_prototypes')

        inter_mode = _ab_get_attr(model, 'interaction_mode', model_args.get('interaction_mode', '(default)'))
        inter_layers = _ab_get_attr(model, 'active_interaction_layers', model_args.get('interaction_layers', '(default)'))

        print(
            "[INFO] Ablation check (structure): "
            f"CA(use_cross_attention) cfg={ca_cfg} model={ca_model} effective={ca_effective}; "
            f"concat_fusion_ablation={concat_active}; "
            f"UP(use_unified_prototypes) cfg={up_cfg} model={up_model}; "
            f"UP-align(use_alignment_unified_prototypes) cfg={up_align_cfg} model={up_align_model}; "
            f"interaction_mode={inter_mode}, layers={inter_layers}"
        )
    except Exception as _e:
        print(f"[WARN] Ablation check (structure) skipped: {_e}")


    # ------------------------
    # train loop
    # ------------------------

    best_epoch = 1
    best_state = None

    runs_dir = os.path.join(PROJECT_ROOT, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    run_tag = _safe_name_part(getattr(args, "run_tag", None))
    variant = cfg.get("ablation", {}).get("mode", "full")
    if variant != "full":
        run_tag = f"{variant}_{run_tag}".rstrip("_")
    tag_suffix = f"_{run_tag}" if run_tag else ""
    best_ckpt_run_path = os.path.join(runs_dir, f"best_{dataset}_{effective_text_model}_{effective_gnn_type}{tag_suffix}_run{run_idx}.pt")
    best_ckpt_alias_path = os.path.join(runs_dir, f"best_{dataset}_{effective_text_model}_{effective_gnn_type}{tag_suffix}.pt")
    import json
    resolved = {'seed': seed, 'model_args': model_args,
                'config': {k:v for k,v in cfg.items() if not k.startswith('_')},
                'split_manifest': cfg.get('_split_manifest'),
                'layer_aggregation': ('learnable_softmax' if model.enable_learnable_layer_aggregation else
                                      'mean' if model.layer_classif_weights is None else 'fixed_weighted'),
                'fusion': 'global_residual_single_key' if getattr(model, 'cross_attention_granularity', 'pooled') == 'pooled' else 'token',
                'descriptor_scaler': cfg.get('_descriptor_scaler'),
                'class_weights': criterion.weight.detach().cpu().tolist() if isinstance(criterion, torch.nn.CrossEntropyLoss) and criterion.weight is not None else None}
    with open(best_ckpt_run_path + '.resolved.json', 'w', encoding='utf-8') as f:
        json.dump(resolved, f, ensure_ascii=False, indent=2, default=str)
    print(f"[INFO] Resolved aggregation={resolved['layer_aggregation']}; fusion={resolved['fusion']}; metadata={best_ckpt_run_path}.resolved.json")

    if model_args["task_type"] == "regression":
        best_val = float("inf")  # lower is better
    else:
        best_val = -float("inf")  # higher is better

    # loss weights / warmup schedule (paper Eq.29)

    prediction_loss_weight = float(_cfg_get(cfg, ['prediction_loss_weight'], ['train','prediction_loss_weight'], default=1.0, cast=float))

    alignment_loss_weight  = float(_cfg_get(cfg, ['alignment_loss_weight'],  ['train','alignment_loss_weight'],  default=0.0, cast=float))

    contrastive_loss_weight= float(_cfg_get(cfg, ['contrastive_loss_weight'],['train','contrastive_loss_weight'],default=0.0, cast=float))

    warmup_epochs  = int(_cfg_get(cfg, ['warmup_epochs'],  ['train','warmup_epochs'],  default=20, cast=int))

    pred_only_epochs = int(_cfg_get(cfg, ['pred_only_epochs'], ['train','pred_only_epochs'], default=5, cast=int))

    grad_clip_norm = float(_cfg_get(cfg, ['grad_clip_norm'], ['train','grad_clip_norm'], default=5.0, cast=float))
    if ablation_mode in {"graph_only", "text_only"}:
        alignment_loss_weight = 0.0
        contrastive_loss_weight = 0.0
        pred_only_epochs = 0
        warmup_epochs = 0

    # ------------------------
    # Ablation switch probe (objectives) - logging only
    # ------------------------
    try:
        al_flag = getattr(model, 'enable_modal_proto_alignment', '(missing)')
        pr_flag = getattr(model, 'enable_contrastive_loss', '(missing)')
        print(
            "[INFO] Ablation check (objectives): "
            f"λ_pred={prediction_loss_weight}, λ_align={alignment_loss_weight}, λ_proto={contrastive_loss_weight}; "
            f"flags: enable_modal_proto_alignment={al_flag}, enable_contrastive_loss={pr_flag}; "
            f"pred_only_epochs={pred_only_epochs}, warmup_epochs={warmup_epochs}"
        )
    except Exception as _e:
        print(f"[WARN] Ablation check (objectives) skipped: {_e}")



    for epoch in range(1, num_epochs + 1):
        # Call train_one_epoch with signature-safe kwargs (different forks use different param names).
        _tr_kwargs = dict(
            model=model,
            data_loader=train_loader,
            train_loader=train_loader,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            train_text_emb=train_text_emb,
            num_epochs=num_epochs,
            train_text_embeddings=train_text_emb,
            text_embeddings=train_text_emb,
            epoch=epoch-1,
            config=cfg,
            cfg=cfg,
            task_type=model_args.get('task_type'),
            num_classes=int(model_args.get('num_classes', 2)) if model_args.get('num_classes') is not None else None,
            prediction_loss_weight=prediction_loss_weight,
            alignment_loss_weight=alignment_loss_weight,
            contrastive_loss_weight=contrastive_loss_weight,
            warmup_epochs=warmup_epochs,
            pred_only_epochs=pred_only_epochs,
            grad_clip_norm=grad_clip_norm,
            descriptor_aux_targets=descriptor_aux_targets,
        )
        _tr_kwargs = _filter_kwargs(train_one_epoch, _tr_kwargs)
        _tr_out = train_one_epoch(**_tr_kwargs)
        if isinstance(_tr_out, (list, tuple)) and len(_tr_out) >= 2:
            tr_loss, tr_metric = _tr_out[0], _tr_out[1]
        else:
            tr_loss, tr_metric = _tr_out, None

        if model.structural_prototype is not None:
            model.structural_prototype.refresh()
        eval_model = model
        if ema_model is not None:
            if epoch >= int(ema_start_epoch):
                _update_ema_model(ema_model, model, ema_decay)
                eval_model = ema_model
            else:
                ema_model.load_state_dict(model.state_dict())

        if model_args["task_type"] == "regression":
            # validate_regression signature-safe call
            _vr_kwargs = dict(
                model=eval_model,
                data_loader=valid_loader,
                valid_loader=valid_loader,
                loader=valid_loader,
                criterion=criterion,
                device=device,
                test_text_embeddings=test_text_emb,
                test_text_emb=test_text_emb,
                valid_text_emb=valid_text_emb,
                train_text_emb=train_text_emb,
                num_epochs=num_epochs,
                valid_text_embeddings=valid_text_emb,
                text_embeddings=valid_text_emb,
                epoch=epoch-1,
                config=cfg,
                cfg=cfg,
                descriptor_aux_targets=descriptor_aux_targets,
            )
            _vr_kwargs = _filter_kwargs(validate_regression, _vr_kwargs)
            _vr_out = validate_regression(**_vr_kwargs)
            # expected: (val_loss, rmse, mae) but be robust
            if isinstance(_vr_out, (list, tuple)) and len(_vr_out) >= 3:
                val_loss, val_rmse, _ = _vr_out[0], _vr_out[1], _vr_out[2]
            elif isinstance(_vr_out, (list, tuple)) and len(_vr_out) >= 2:
                val_loss, val_rmse, _ = _vr_out[0], _vr_out[1], None
            else:
                val_loss, val_rmse, _ = _vr_out, None, None

            # keep smallest RMSE
            if val_rmse < best_val:
                best_val = val_rmse
                best_epoch = epoch
                best_state = copy.deepcopy(eval_model.state_dict())
                torch.save(best_state, best_ckpt_run_path)
                torch.save(best_state, best_ckpt_alias_path)

            if scheduler is not None:
                scheduler.step()

            lr = optimizer.param_groups[0].get("lr", 0.0)
            print(
                f"[Epoch {epoch}] train_loss={tr_loss:.4f}, train_rmse={tr_metric:.4f}, "
                f"val_loss={val_loss:.4f}, val_rmse={val_rmse:.4f}, lr={lr:.6f}"
            )

        else:
            val_loss, val_acc, val_auc = validate(
                model=eval_model,
                data_loader=valid_loader,
                criterion=criterion,
                device=device,
                valid_text_embeddings=valid_text_emb,
                epoch=epoch-1,
                config=cfg,
                num_classes=int(model_args.get("num_classes", 2)),
            )

            # prefer AUC if available
            score = float(val_auc) if val_auc is not None else float(val_acc)
            if score > best_val:
                best_val = score
                best_epoch = epoch
                best_state = copy.deepcopy(eval_model.state_dict())
                torch.save(best_state, best_ckpt_run_path)
                torch.save(best_state, best_ckpt_alias_path)

            if scheduler is not None:
                scheduler.step()

            lr = optimizer.param_groups[0].get("lr", 0.0)
            print(
                f"[Epoch {epoch}] train_loss={tr_loss:.4f}, train_metric={tr_metric:.4f}, "
                f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, val_auc={val_auc}, lr={lr:.6f}"
            )

    # load best
    if best_state is None:
        raise RuntimeError("No valid validation checkpoint")
    model.load_state_dict(best_state)

    # ------------------------
    # test
    # ------------------------
    if model_args["task_type"] == "regression":
        test_rmse, test_mae = eval_regression(
            model=model,
            data_loader=test_loader,
            device=device,
            test_text_embeddings=test_text_emb,
            config=cfg,
            descriptor_aux_targets=descriptor_aux_targets,
        )

        # RMSE/MAE must be >= 0; guard against accidental sign inversions
        test_rmse = float(abs(test_rmse))
        test_mae = float(abs(test_mae))

        print(f"[RUN {run_idx}] best_epoch={best_epoch} | Test RMSE={test_rmse:.4f}, MAE={test_mae:.4f}")
        return {
            "best_epoch": best_epoch,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
        }

    # classification
    test_loss, test_acc, test_auc = test_eval(
        model=model,
        data_loader=test_loader,
        criterion=criterion,
        device=device,
        test_text_embeddings=test_text_emb,
        config=cfg,
        num_classes=int(model_args.get("num_classes", 2)),
    )

    print(f"[RUN {run_idx}] best_epoch={best_epoch} | Test metric={test_auc if test_auc is not None else test_acc}")
    # t-SNE visualization has been moved to a standalone script to keep training entrypoints focused
    # and to avoid changing runtime behavior/metrics during normal training.

    return {
        "best_epoch": best_epoch,
        "test_acc": float(test_acc),
        "test_auc": None if test_auc is None else float(test_auc),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--text_model", type=str, default=None, help="Text backbone / embedding source, e.g. scibert, bert, qwen, llama")
    parser.add_argument("--gnn_type", type=str, default=None, help="Graph backbone, e.g. gin, gcn, gat, gmt, molmcl")
    parser.add_argument("--base_seed", type=int, default=2025)
    parser.add_argument("--num_runs", type=int, default=5)
    parser.add_argument("--run_tag", type=str, default=None, help="Optional suffix for checkpoint names, useful for sweeps")
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--prediction_loss_weight", type=float, default=None)
    parser.add_argument("--alignment_loss_weight", type=float, default=None)
    parser.add_argument("--contrastive_loss_weight", type=float, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=None)
    parser.add_argument("--pred_only_epochs", type=int, default=None)
    parser.add_argument("--grad_clip_norm", type=float, default=None)
    parser.add_argument("--regression_loss", type=str, default=None, choices=["mse", "smoothl1", "l1"])
    parser.add_argument("--smoothl1_beta", type=float, default=None)
    parser.add_argument("--num_proto_per_class", type=int, default=None)
    parser.add_argument("--proto_top_k", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--text_num_layers", type=int, default=None)
    parser.add_argument("--cross_modal_update_scale", type=float, default=None)
    parser.add_argument("--descriptor_fusion_gate_init", type=float, default=None)
    parser.add_argument("--descriptor_fusion_scale", type=float, default=None)
    parser.add_argument("--disable_descriptor_fusion_branch", action="store_true")
    parser.add_argument("--ablation_mode", type=str, default=None, choices=VARIANTS)
    parser.add_argument("--concat_fusion_ablation", action="store_true")

    args = parser.parse_args()

    base_cfg = _apply_cli_overrides(_read_yaml(args.config_file), args)

    # If multitask dataset, forward to main_multitask.py
    dataset = str(args.dataset).lower()
    if _should_forward_to_multitask(dataset, base_cfg):
        mt_path = str(Path(PROJECT_ROOT) / "main" / "main_multitask.py")
        mt_argv = [
            mt_path,
            "--config_file",
            args.config_file,
            "--dataset",
            args.dataset,
            "--runs",
            str(args.num_runs),
            "--seed",
            str(args.base_seed),
        ]
        if args.text_model is not None:
            mt_argv += ["--text_model", args.text_model]
        if args.gnn_type is not None:
            mt_argv += ["--gnn_type", args.gnn_type]
        forward_map = [
            ("run_tag", "--run_tag"),
            ("num_epochs", "--epochs"),
            ("batch_size", "--batch_size"),
            ("lr", "--lr"),
            ("weight_decay", "--weight_decay"),
            ("prediction_loss_weight", "--lambda_pred"),
            ("alignment_loss_weight", "--lambda_align"),
            ("contrastive_loss_weight", "--lambda_proto"),
            ("warmup_epochs", "--warmup_epochs"),
            ("pred_only_epochs", "--pred_only_epochs"),
            ("num_proto_per_class", "--num_proto_per_class"),
            ("proto_top_k", "--proto_top_k"),
            ("cross_modal_update_scale", "--cross_modal_update_scale"),
            ("ablation_mode", "--ablation_mode"),
        ]
        for attr, flag in forward_map:
            value = getattr(args, attr, None)
            if value is not None:
                mt_argv += [flag, str(value)]
        if args.concat_fusion_ablation:
            mt_argv += ["--concat_fusion_ablation"]
        sys.argv = mt_argv
        runpy.run_path(mt_path, run_name="__main__")
        return

    # single-task
    results = []
    rmse_list = []
    mae_list = []
    auc_list = []
    acc_list = []

    for i in range(args.num_runs):
        seed = args.base_seed + i
        print(f"\n================ Run {i+1}/{args.num_runs} | seed={seed} ================")
        out = run_once(i + 1, seed, base_cfg, args)
        results.append(out)

        if "test_rmse" in out:
            rmse_list.append(out["test_rmse"])
            mae_list.append(out["test_mae"])
        else:
            acc_list.append(out["test_acc"])
            if out["test_auc"] is not None:
                auc_list.append(out["test_auc"])

    print("\n================ Summary (Single) ================")
    print(f"Runs: {args.num_runs} | Seeds: {args.base_seed}..{args.base_seed+args.num_runs-1}")

    if rmse_list:
        rmse_mean = float(np.mean(rmse_list))
        rmse_std = float(np.std(rmse_list, ddof=1) if len(rmse_list) > 1 else 0.0)
        mae_mean = float(np.mean(mae_list))
        mae_std = float(np.std(mae_list, ddof=1) if len(mae_list) > 1 else 0.0)
        print(f"Test RMSE: mean={rmse_mean:.4f}, std={rmse_std:.4f} (mean±std={rmse_mean:.4f}±{rmse_std:.4f})")
        print(f"Test MAE : mean={mae_mean:.4f}, std={mae_std:.4f} (mean±std={mae_mean:.4f}±{mae_std:.4f})")
    else:
        acc_mean = float(np.mean(acc_list))
        acc_std = float(np.std(acc_list, ddof=1) if len(acc_list) > 1 else 0.0)
        print(f"Test ACC: mean={acc_mean:.4f}, std={acc_std:.4f} (mean±std={acc_mean:.4f}±{acc_std:.4f})")
        if auc_list:
            auc_mean = float(np.mean(auc_list))
            auc_std = float(np.std(auc_list, ddof=1) if len(auc_list) > 1 else 0.0)
            print(f"Test AUC: mean={auc_mean:.4f}, std={auc_std:.4f} (mean±std={auc_mean:.4f}±{auc_std:.4f})")


if __name__ == "__main__":
    main()
