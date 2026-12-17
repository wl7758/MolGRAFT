"""Apply the nine released scaffold partitions to locally generated MolGRAFT features."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_processing.scaffold_split import achiral_scaffold, resolve_smiles

SPLITS = ROOT / "configs" / "scaffold_splits.json"
PROTOCOL = "scage_official_scaffold_v1"


@torch.inference_mode()
def prepare_tokens(source, dest, dataset, order, sentences, digest, encoder):
    """Build the optional atom-to-token control from the same cached descriptions."""
    from transformers import AutoModel, AutoTokenizer

    path = source / f"{dataset}_deepseek_text.json"
    records = json.loads(path.read_text(encoding="utf-8"))["records"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(encoder)
    model = AutoModel.from_pretrained(encoder, attn_implementation="eager").to(device).eval()
    states = []
    for start in range(0, len(order), 16):
        ids = order[start:start + 16]
        texts = [records[i]["text"] for i in ids]
        inputs = tokenizer(texts, padding="max_length", truncation=True, max_length=512, return_tensors="pt")
        hidden = model(**inputs.to(device)).last_hidden_state.cpu()
        mask = inputs["attention_mask"].bool().cpu()
        for row, valid, i in zip(hidden, mask, ids):
            tokens = row[valid].contiguous()
            pooled = torch.nn.functional.normalize(tokens.mean(0), dim=0)
            if not torch.allclose(pooled, sentences[i], atol=2e-5, rtol=0):
                raise ValueError(f"{dataset}: SciBERT sentence and token features differ at source row {i}")
            states.append(tokens)
    torch.save(dict(states=states, membership_sha256=digest), dest / "scibert_tokens.pt")


def prepare(dataset, spec, source_root, output_root, token_encoder=None):
    folder = "processed_" + dataset
    source, dest = source_root / folder, output_root / folder
    if source.resolve() == dest.resolve():
        raise ValueError("Keep the original input files separate from the aligned features")
    graph_file = f"{dataset}_full_graphs_molmcl_super_rich.pt"
    text_file = f"{dataset}_full_text_embeddings_scibert.pt"
    graphs = torch.load(source / graph_file, map_location="cpu", weights_only=False)
    text = torch.load(source / text_file, map_location="cpu", weights_only=True)
    if len(graphs) != spec["source_rows"] or len(text) != len(graphs):
        raise ValueError(f"{dataset}: expected {spec['source_rows']} matching graph and text rows")
    if text.ndim != 2 or not torch.isfinite(text).all() or (text == 0).all(dim=1).any():
        raise ValueError(f"{dataset}: incomplete sentence embedding cache")

    # The released ESOL cohort is a reordered subset of the cleaned inputs.
    order = spec.get("source_order", list(range(len(graphs))))
    smiles, ids = resolve_smiles(graphs, dataset, source, {})
    if ids != list(range(len(graphs))) or len(set(order)) != len(order):
        raise ValueError(f"{dataset}: graph IDs or source order are inconsistent")
    graphs = [graphs[i] for i in order]
    smiles = [smiles[i] for i in order]
    labels = np.stack([graph.y.numpy().reshape(-1) for graph in graphs]).astype("<f4")
    if dataset not in {"esol", "freesolv", "lipophilicity"}:
        labels[~np.isfinite(labels) | (labels < 0)] = -1
    if hashlib.sha256(labels.tobytes()).hexdigest() != spec["labels_sha256"]:
        raise ValueError(f"{dataset}: labels, task order or missing-value mask differ from the reference")

    parts = {key: spec[key] for key in ("train", "valid", "test")}
    if sorted(i for part in parts.values() for i in part) != list(range(len(graphs))):
        raise ValueError(f"{dataset}: split indices must cover each molecule once")
    rows = [
        dict(split=split, input_index=i, graph_id=i, smiles=smiles[i],
             scaffold=achiral_scaffold(Chem.MolFromSmiles(smiles[i])))
        for split, indices in parts.items() for i in indices
    ]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if digest != spec["membership_sha256"]:
        raise ValueError(f"{dataset}: molecule identities, scaffolds or split membership differ from the reference")

    for i, graph in enumerate(graphs):
        graph.graph_id = torch.tensor(i, dtype=torch.long)
        graph.smiles = smiles[i]
        graph.y = torch.from_numpy(labels[i]).clone().view_as(graph.y)
    meta = dict(strategy="scaffold", protocol=PROTOCOL, requested_seed=42, split_seed_used=False,
                membership_sha256=digest, sizes={key: len(part) for key, part in parts.items()},
                labels_sha256=spec["labels_sha256"], official_indices_sha256=spec["official_indices_sha256"])
    dest.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, dest / graph_file)
    torch.save(text[order], dest / text_file)
    with (dest / f"{dataset}_cleaned_for_text.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["smiles"], *[[s] for s in smiles]])
    with (dest / "official_split.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (dest / "official_split.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if token_encoder:
        prepare_tokens(source, dest, dataset, order, text, digest, token_encoder)
    print(f"[OK] {dataset} {meta['sizes']}  {digest}", flush=True)


def main():
    specs = json.loads(SPLITS.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(specs), required=True)
    parser.add_argument("--source-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data" / "scage_official")
    parser.add_argument("--with-tokens", action="store_true", help="Also prepare the cross-attention control")
    parser.add_argument("--scibert-path", default="allenai/scibert_scivocab_uncased")
    args = parser.parse_args()
    for dataset in args.datasets:
        prepare(dataset, specs[dataset], args.source_root, args.output_root,
                args.scibert_path if args.with_tokens else None)


if __name__ == "__main__":
    main()
