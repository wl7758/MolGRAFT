#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
sdf_to_deepseek_desc2.py
SMILES/Mol (SDF) -> DeepSeek description -> SciBERT embedding (768d by default)

Key fixes for "zero_rows" / "records != total":
- Always produce a description for every molecule (DeepSeek failure -> deterministic fallback text)
- Always produce an embedding for every molecule (fallback text always embeds to non-zero)
- Resume mode will re-run any rows that are still zero vectors
- Never exits non-zero just because some rows are zero (prints warnings instead)

Environment:
- DEEPSEEK_API_KEY: required for DeepSeek API
"""

import os
import json
import time
import argparse
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm
from rdkit import Chem
from transformers import AutoTokenizer, AutoModel

try:
    # The project already uses OpenAI SDK with DeepSeek base_url
    from openai import OpenAI
except Exception:
    OpenAI = None


PROMPT_TEMPLATE = (
    "Please describe only the directly inferable structural and physicochemical features of the following molecule. "
    "Start your reply with: \"The molecule is ...\" and reply in ONE sentence.\n\n"
    "Focus on the main scaffold or ring systems, aromatic or aliphatic character, key functional groups, hetero atoms, "
    "hydrogen-bond donor and acceptor characteristics, formal charge or ionizable motifs if clearly present, "
    "polarity or hydrophobicity related cues, and rigidity or flexibility if evident.\n\n"
    "Do NOT speculate about biological activity, target proteins, therapeutic use, disease relevance, or mechanism of action. "
    "Do NOT use generic or repetitive stock phrases such as \"synthetic small molecule\", \"candidate drug\", "
    "\"kinase inhibitor\", \"biochemical probe\", \"oncology-related\", or \"therapeutic agent\". "
    "Do NOT guess molecular function or application. "
    "Keep the description factual, compact, specific, and structurally discriminative.\n\n"
    "SMILES: {smiles}\n"
)


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean pool over tokens with attention mask."""
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-9)
    return summed / denom


@torch.no_grad()
def scibert_embed(text: str, tokenizer, model, device: torch.device) -> torch.Tensor:
    tok = tokenizer(
        text,
        max_length=512,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )
    tok = {k: v.to(device) for k, v in tok.items()}
    out = model(**tok)
    emb = mean_pool(out.last_hidden_state, tok["attention_mask"])
    return emb.squeeze(0).detach().cpu()


def safe_smiles(mol: Optional[Chem.Mol]) -> str:
    if mol is None:
        return ""
    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return ""


def deepseek_generate_one_sentence(
    client,
    model_name: str,
    smiles: str,
    max_retries: int = 3,
    sleep_sec: float = 1.0
) -> str:
    """Call DeepSeek; on failure return empty string (caller will fallback)."""
    prompt = PROMPT_TEMPLATE.format(smiles=smiles if smiles else "N/A")
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are a chemistry expert."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            ans = (resp.choices[0].message.content or "").strip()
            if ans:
                return ans
            last_err = RuntimeError("Empty response")
        except Exception as e:
            last_err = e
        time.sleep(sleep_sec * attempt)
    return ""


def fallback_text(smiles: str) -> str:
    # Deterministic & always non-empty, so SciBERT won't produce all-zero embeddings.
    if smiles:
        return f"The molecule is described by the SMILES string {smiles}."
    return "The molecule is unavailable or invalid; no structural description could be produced."


def load_existing(output_pt: str, output_json: str) -> Tuple[Optional[torch.Tensor], Dict[str, Any]]:
    emb = None
    meta: Dict[str, Any] = {}
    if os.path.exists(output_pt):
        try:
            emb = torch.load(output_pt, map_location="cpu")
        except Exception:
            emb = None
    if os.path.exists(output_json):
        try:
            with open(output_json, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
    return emb, meta


def save_all(output_pt: str, output_json: str, embeds: torch.Tensor, meta: Dict[str, Any]) -> None:
    tmp_pt = output_pt + ".tmp"
    tmp_json = output_json + ".tmp"
    torch.save(embeds, tmp_pt)
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(tmp_pt, output_pt)
    os.replace(tmp_json, output_json)


def is_zero_row(row: torch.Tensor) -> bool:
    return float(row.abs().sum().item()) == 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_sdf", required=True, help="Input SDF path")
    parser.add_argument("--output_json", required=True, help="Output JSON path")
    parser.add_argument("--output_pt", required=True, help="Output PT path")
    parser.add_argument("--scibert_path", required=True, help="Local SciBERT directory or HF repo id")
    parser.add_argument("--deepseek_model", default="deepseek-chat")
    parser.add_argument("--deepseek_base_url", default="https://api.deepseek.com")
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--truncate_dim", type=int, default=0, help="0 means keep full 768 dims")
    parser.add_argument("--normalize", action="store_true", help="L2 normalize embeddings")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output_pt/output_json")
    parser.add_argument("--max_mols", type=int, default=None, help="For debugging: only process first N mols")
    parser.add_argument("--save_every", type=int, default=10, help="Save every N molecules")
    parser.add_argument("--max_retries", type=int, default=3, help="DeepSeek max retries")
    args = parser.parse_args()

    # --- device ---
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    # --- read SDF ---
    suppl = Chem.SDMolSupplier(args.input_sdf)
    mols = list(suppl)
    if args.max_mols is not None:
        mols = mols[: int(args.max_mols)]
    n = len(mols)

    # --- load SciBERT ---
    tokenizer = AutoTokenizer.from_pretrained(args.scibert_path)
    model = AutoModel.from_pretrained(args.scibert_path).to(device)
    model.eval()

    # --- DeepSeek client ---
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if OpenAI is None:
        raise RuntimeError("openai package is required. Please pip install openai")
    if not api_key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY in environment variables.")
    client = OpenAI(api_key=api_key, base_url=args.deepseek_base_url)

    # --- resume ---
    embeds = torch.zeros((n, 768), dtype=torch.float32)
    meta: Dict[str, Any] = {
        "model": args.deepseek_model,
        "base_url": args.deepseek_base_url,
        "scibert_path": args.scibert_path,
        "records": [],
        "target_dim": 768,
    }

    if args.resume:
        old_emb, old_meta = load_existing(args.output_pt, args.output_json)
        if isinstance(old_emb, torch.Tensor) and old_emb.ndim == 2 and old_emb.shape[0] == n:
            if old_emb.shape[1] == 768:
                embeds = old_emb.clone().float()
            else:
                # accept old dim if equals truncate_dim; else reinit
                embeds[:, : min(768, old_emb.shape[1])] = old_emb[:, : min(768, old_emb.shape[1])].float()
        if isinstance(old_meta, dict) and "records" in old_meta:
            # Keep any previous record info; we'll overwrite per-index below.
            meta.update({k: v for k, v in old_meta.items() if k != "records"})
            if isinstance(old_meta.get("records"), list):
                # build index->record
                idx_map = {}
                for r in old_meta["records"]:
                    if isinstance(r, dict) and "idx" in r:
                        idx_map[int(r["idx"])] = r
                # initialize records list length n
                meta["records"] = [idx_map.get(i, {"idx": i}) for i in range(n)]
        else:
            meta["records"] = [{"idx": i} for i in range(n)]
    else:
        meta["records"] = [{"idx": i} for i in range(n)]

    # ensure records length == n
    if not isinstance(meta.get("records"), list) or len(meta["records"]) != n:
        meta["records"] = [{"idx": i} for i in range(n)]

    # --- main loop ---
    for i, mol in enumerate(tqdm(mols, desc="Processing molecules")):
        # resume skip condition: non-zero row already exists
        if args.resume and i < embeds.shape[0] and not is_zero_row(embeds[i]):
            continue

        smiles = safe_smiles(mol)
        desc = deepseek_generate_one_sentence(
            client=client,
            model_name=args.deepseek_model,
            smiles=smiles,
            max_retries=args.max_retries,
            sleep_sec=1.0,
        )
        if not desc:
            desc = fallback_text(smiles)

        emb = scibert_embed(desc, tokenizer, model, device)

        if args.normalize:
            emb = F.normalize(emb, p=2, dim=0)

        # truncate (optional)
        if args.truncate_dim and args.truncate_dim > 0:
            emb = emb[: args.truncate_dim]

        # place into tensor (keep tensor 768d; if truncated, store in first dims)
        if emb.numel() == 768:
            embeds[i] = emb.float()
        else:
            embeds[i].zero_()
            embeds[i, : emb.numel()] = emb.float()

        # meta record
        rec = {
            "idx": i,
            "smiles": smiles,
            "text": desc,
        }
        meta["records"][i] = rec

        if args.save_every and (i + 1) % int(args.save_every) == 0:
            save_all(args.output_pt, args.output_json, embeds, meta)

    # final save
    save_all(args.output_pt, args.output_json, embeds, meta)

    # report
    zero_rows = int((embeds.abs().sum(dim=1) == 0).sum().item())
    target_dim = int(args.truncate_dim) if args.truncate_dim and args.truncate_dim > 0 else 768
    print(f"[OK] Done. records={n} target_dim={target_dim}")
    print(f"[OK] Saved JSON: {args.output_json}")
    print(f"[OK] Saved PT  : {args.output_pt}")
    if zero_rows > 0:
        print(f"[WARN] zero_rows={zero_rows}. Some embeddings are still all-zero (unexpected).")
        # print up to first 50 indices to help debugging
        idxs = (embeds.abs().sum(dim=1) == 0).nonzero().view(-1).tolist()
        print(f"[WARN] zero_row_indices(first50)={idxs[:50]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
