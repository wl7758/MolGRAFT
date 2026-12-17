"""Shared switches for the full model and its matched ablations."""

import json
from pathlib import Path

import torch

from models.token_attention import TokenCache

from models.structural_prototype import build_structural_prototype

VARIANTS = ("full", "graph_only", "text_only", "cross_attention", "without_prototype")


def configure_variant(config):
    """Resolve the two multimodal controls before initializing the encoders."""
    mode = str(config.get("ablation", {}).get("mode", "full")).lower().strip()
    if mode not in VARIANTS:
        raise ValueError(f"Unknown model variant {mode!r}")
    config.setdefault("ablation", {})["mode"] = mode
    options = config.setdefault("readout", {})
    if mode in {"graph_only", "text_only", "without_prototype"}:
        options["structural_gain"] = 0.0
        for section in (config, config.setdefault("train", {})):
            section.update(alignment_loss_weight=0.0, contrastive_loss_weight=0.0)
    if mode in {"graph_only", "text_only", "cross_attention"} or config["model_args"].get("concat_fusion_ablation"):
        options["atom_scale"] = 0.0
    if mode in {"graph_only", "text_only"}:
        return mode
    return "full"


def remove_prototypes(model):
    """Keep common parameter initialization and remove the semantic prototype bank."""
    for name in ('use_unified_prototypes', 'local_use_unified',
                 'use_alignment_unified_prototypes', 'local_use_alignment_unified',
                 'enable_modal_proto_alignment', 'local_enable_modal_proto_alignment',
                 'enable_inter_class_contrastive', 'local_enable_inter_class_contrastive',
                 'enable_contrastive_loss', 'enable_paper_objectives',
                 'enable_proto_merging', 'enable_local_topk_inference',
                 'enable_value_aware_regression_prototypes'):
        if hasattr(model, name):
            setattr(model, name, False)
    for name in list(model._parameters) + list(model._modules):
        if "proto" in name and ("vectors" in name or name.endswith("loss_log_var")):
            setattr(model, name, None)


def configure_readout(model, config, train_loader):
    """Attach the readout before constructing the optimizer."""
    mode = config.get("ablation", {}).get("mode", "full")
    if mode == "cross_attention":
        if model.molmcl_encoder is None or model.concat_fusion_ablation:
            raise ValueError("The cross-attention control requires the MolMCL graph encoder and both branches")
        manifest = Path(config["_split_manifest"])
        digest = json.loads(manifest.read_text(encoding="utf-8"))["membership_sha256"]
        model.token_cache = TokenCache(manifest.parent, digest)
    if mode == "without_prototype":
        remove_prototypes(model)
    model.atom_scale = float(config.get("readout", {}).get("atom_scale", 0))
    if model.atom_scale and (model.molmcl_encoder is None or not model.enable_multilayer_supervision
                             or model.cross_attention_granularity == "token"):
        raise ValueError("Atom readout requires pooled MolMCL interactions and per-layer heads")
    last = model.layer_classifiers[-1]
    end = last[-1] if isinstance(last, torch.nn.Sequential) else last
    model.structural_prototype = build_structural_prototype(config, train_loader, end.out_features)
    print(f"[INFO] MolGRAFT variant={mode}, atom_scale={model.atom_scale}")
