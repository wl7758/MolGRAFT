# -*- coding: utf-8 -*-
"""
process_raw_datasets.py (patched)

Goal: preserve the established multitask preprocessing behavior
(tox21/sider/toxcast/muv/clintox), while keeping your SciBERT text pipeline
(SMILES -> SDF -> DeepSeek -> SciBERT) unchanged.

Key fixes vs your current error:
- Never access cfg["label_col"] for multitask datasets (avoids KeyError 'label_col')
- Prefer canonical MoleculeNet task column lists when available (paper/multi logic)
- Robust fallback: if canonical columns are missing in your CSV, auto-detect task columns
- Keep graphs/text aligned to SDF-kept indices for SciBERT pipeline

Outputs (per dataset):
- processed_{dataset}/{dataset}_full_graphs_{graph_feat_type}.pt
- processed_{dataset}/{dataset}_full_text_embeddings_scibert.pt
- processed_{dataset}/{dataset}_cleaned_for_text.csv
- processed_{dataset}/{dataset}_all.sdf / {dataset}_deepseek_text.json (cache)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from transformers import AutoModel, AutoTokenizer

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit import RDConfig
from rdkit.Chem import ChemicalFeatures
from torch_geometric.data import Data
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ----------------------- dataset configs -----------------------

DATASET_CONFIGS: Dict[str, Dict] = {
    # This script is intentionally run from data/, where the download helper
    # stores the raw CSV files and where processed_<dataset>/ is created.
    "bace": {"file": "bace.csv", "smiles_col": "mol", "label_col": "Class", "task_type": "classification"},
    "bbbp": {"file": "BBBP.csv", "smiles_col": "smiles", "label_col": "p_np", "task_type": "classification"},
    "hiv": {"file": "hiv.csv", "smiles_col": "smiles", "label_col": "HIV_active", "task_type": "classification"},
    "esol": {"file": "esol.csv", "smiles_col": "smiles", "label_col": "measured log solubility in mols per litre", "task_type": "regression"},
    "freesolv": {"file": "freesolv.csv", "smiles_col": "smiles", "label_col": "expt", "task_type": "regression"},
    "lipophilicity": {"file": "lipophilicity.csv", "smiles_col": "smiles", "label_col": "exp", "task_type": "regression"},

    # multitask datasets (paper/multi)
    "tox21": {"file": "tox21.csv", "smiles_col": "smiles", "task_type": "multitask", "label_cols": "CANONICAL"},
    "sider": {"file": "sider.csv", "smiles_col": "smiles", "task_type": "multitask", "label_cols": "CANONICAL"},
    "toxcast": {"file": "toxcast.csv", "smiles_col": "smiles", "task_type": "multitask", "label_cols": "AUTO_ALL_EXCEPT_SMILES"},
    "muv": {"file": "muv.csv", "smiles_col": "smiles", "task_type": "multitask", "label_cols": "CANONICAL"},
    "clintox": {"file": "clintox.csv", "smiles_col": "smiles", "task_type": "multitask", "label_cols": "CANONICAL"},
}

# Canonical MoleculeNet task columns (paper-style). We will use intersection with your CSV columns.
TOX21_TASKS = [
    "NR-AR","NR-AR-LBD","NR-AhR","NR-Aromatase","NR-ER","NR-ER-LBD","NR-PPAR-gamma",
    "SR-ARE","SR-ATAD5","SR-HSE","SR-MMP","SR-p53"
]
CLINTOX_TASKS = ["CT_TOX", "FDA_APPROVED"]

# Common SIDER task names in MoleculeNet (27). Use intersection (robust to missing columns).
SIDER_TASKS = [
    "Hepatobiliary disorders","Metabolism and nutrition disorders","Product issues","Eye disorders",
    "Investigations","Musculoskeletal and connective tissue disorders","Gastrointestinal disorders",
    "Social circumstances","Immune system disorders","Reproductive system and breast disorders",
    "Neoplasms benign, malignant and unspecified (incl cysts and polyps)","General disorders and administration site conditions",
    "Endocrine disorders","Surgical and medical procedures","Vascular disorders","Blood and lymphatic system disorders",
    "Skin and subcutaneous tissue disorders","Congenital, familial and genetic disorders","Infections and infestations",
    "Respiratory, thoracic and mediastinal disorders","Psychiatric disorders","Renal and urinary disorders",
    "Pregnancy, puerperium and perinatal conditions","Ear and labyrinth disorders","Cardiac disorders",
    "Nervous system disorders","Injury, poisoning and procedural complications"
]

# MUV tasks (17) in MoleculeNet are usually named like "MUV-466", ...
MUV_TASKS = [
    "MUV-466","MUV-548","MUV-600","MUV-644","MUV-652","MUV-689","MUV-692","MUV-712","MUV-713",
    "MUV-733","MUV-737","MUV-810","MUV-832","MUV-846","MUV-852","MUV-858","MUV-859"
]

# ----------------------- helpers -----------------------

def get_optimal_device() -> str:
    if torch.cuda.is_available():
        print("✓ CUDA device detected, will use GPU acceleration")
        return "cuda"
    print("✓ Using CPU")
    return "cpu"

def _run_subprocess(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True)

def is_valid_embedding_cache(pt_path: str, expected_n: int) -> bool:
    try:
        x = torch.load(pt_path, map_location="cpu", weights_only=False)
    except TypeError:
        x = torch.load(pt_path, map_location="cpu")

    if not torch.is_tensor(x):
        return False

    if int(x.shape[0]) != int(expected_n):
        return False

    # Guard against partially written/resumed caches that already have the full
    # outer shape but still contain many all-zero rows.
    try:
        if x.ndim >= 2:
            nonzero_rows = (x.abs().sum(dim=tuple(range(1, x.ndim))) > 0).sum().item()
            if int(nonzero_rows) != int(expected_n):
                print(f"  ! Ignoring incomplete embedding cache: {pt_path} (nonzero_rows={nonzero_rows}/{expected_n})")
                return False
        elif x.ndim == 1:
            nonzero_rows = (x.abs() > 0).sum().item()
            if int(nonzero_rows) != int(expected_n):
                print(f"  ! Ignoring incomplete embedding cache: {pt_path} (nonzero_entries={nonzero_rows}/{expected_n})")
                return False
    except Exception:
        return False

    return True

def _extract_kept_indices_from_sdf(sdf_path: Path, name_prefix: str, expected_df_len: int) -> List[int]:
    # Parse mol names like mol_{row_idx}
    kept: List[int] = []
    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False)
    for mol in suppl:
        if mol is None:
            continue
        name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
        if name.startswith(name_prefix):
            try:
                kept.append(int(name[len(name_prefix):]))
            except Exception:
                continue
    if len(kept) != expected_df_len:
        raise ValueError("An SDF row or molecule ID is missing")
    return kept

def _norm_label(v) -> float:
    # Multi logic: NaN -> -1; keep {-1,0,1}
    try:
        if pd.isna(v):
            return -1.0
    except Exception:
        pass
    try:
        fv = float(v)
    except Exception:
        return -1.0
    if fv > 0.5:
        return 1.0
    if fv < -0.5:
        return -1.0
    return 0.0

def _detect_task_cols_auto_all_except_smiles(df: pd.DataFrame, smiles_col: str) -> List[str]:
    # ToxCast-style logic: all columns except SMILES and obvious metadata columns.
    exclude = {smiles_col, "smiles", "SMILES", "mol", "Mol", "id", "ID", "idx", "index", "mol_id", "cid", "CID", "Name", "name"}
    cols = [c for c in df.columns if c not in exclude]
    # keep only columns that are numeric or can be coerced
    good = []
    for c in cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            good.append(c)
        else:
            # try coerce few values
            s = pd.to_numeric(df[c], errors="coerce")
            if np.isfinite(s.to_numpy()).any():
                good.append(c)
    return good

def _pick_canonical_cols(df: pd.DataFrame, dataset_name: str) -> List[str]:
    cols = set(df.columns)
    if dataset_name == "tox21":
        cand = [c for c in TOX21_TASKS if c in cols]
        return cand
    if dataset_name == "clintox":
        cand = [c for c in CLINTOX_TASKS if c in cols]
        return cand
    if dataset_name == "sider":
        cand = [c for c in SIDER_TASKS if c in cols]
        # some sider CSVs use shorter codes; if intersection too small, fallback later
        return cand
    if dataset_name == "muv":
        cand = [c for c in MUV_TASKS if c in cols]
        return cand
    return []

# ----------------------- graph featurization (multi-style) -----------------------


# ----------------------- MolMCL (super_rich) graph features -----------------------
# The MolMCL released checkpoints use GROVER/KANO-style "super_rich" atom/bond features:
#   atom_feat_dim = 170, bond_feat_dim = 14
# This implementation is adapted from the official MolMCL repository:
# https://github.com/yuewan2/MolMCL

# Allowable feature values (for one-hot encodings)
allowable_features = {
    'possible_atomic_num_list': list(range(119)),
    'possible_degree_list': [0, 1, 2, 3, 4, 5],
    'possible_formal_charge_list': [-1, -2, 1, 2, 0],
    'possible_chirality_list': [
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
        Chem.rdchem.ChiralType.CHI_OTHER
    ],
    'possible_numH_list': [0, 1, 2, 3, 4],
    'possible_hybridization_list': [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2
    ],
    'possible_implicit_valence_list': [0, 1, 2, 3, 4, 5, 6],
    'possible_bonds': [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC
    ],
}

def onek_encoding_unk(value, choices):
    """One-hot encoding with an extra 'unknown' bucket at the end."""
    encoding = [0] * (len(choices) + 1)
    index = choices.index(value) if value in choices else -1
    encoding[index] = 1
    return encoding

# SMARTS patterns for functional group flags (same as MolMCL)
donor_smarts = Chem.MolFromSmarts('[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1]')
acceptor_smarts = Chem.MolFromSmarts(
    '[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),'
    '$([O,S;H0;v2]),'
    '$([O,S;-]),'
    '$([N;v3;!$(N-*=[O,N,P,S])]),'
    'n]'
)
acid_smarts = Chem.MolFromSmarts('[$([C,S](=[O,S,P])-[O;H1,-1])]')
base_smarts = Chem.MolFromSmarts(
    '[#7;+,$([N;H2&+0][$([C,a]);!$([C,a](=O))]),'
    '$([N;H1&+0]([$([C,a]);!$([C,a](=O))])[$([C,a]);!$([C,a](=O))]),'
    '$([N;H0&+0]([$([C,a]);!$([C,a](=O))])([$([C,a]);!$([C,a](=O))])[$([C,a]);!$([C,a](=O))])]'
)

# RDKit chemical feature factory
_fdef_name = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
_feature_factory = ChemicalFeatures.BuildFeatureFactory(_fdef_name)


def mol_to_graph_data_obj_super_rich(mol: Chem.Mol) -> Data:
    """
    Convert an RDKit Mol into a PyG Data object using MolMCL's super_rich features.
    Returns Data(x, edge_index, edge_attr).
    """
    acceptors = {i[0] for i in mol.GetSubstructMatches(acceptor_smarts)}
    donors = {i[0] for i in mol.GetSubstructMatches(donor_smarts)}
    acids = {i[0] for i in mol.GetSubstructMatches(acid_smarts)}
    bases = {i[0] for i in mol.GetSubstructMatches(base_smarts)}

    atom_features_list: List[List[int]] = []
    for atom in mol.GetAtoms():
        feats: List[Union[int, float]] = []
        feats += onek_encoding_unk(atom.GetAtomicNum() - 1, allowable_features['possible_atomic_num_list'])
        feats += onek_encoding_unk(atom.GetTotalDegree(), allowable_features['possible_degree_list'])
        feats += onek_encoding_unk(atom.GetFormalCharge(), allowable_features['possible_formal_charge_list'])
        feats += onek_encoding_unk(atom.GetChiralTag(), allowable_features['possible_chirality_list'])
        feats += onek_encoding_unk(atom.GetTotalNumHs(), allowable_features['possible_numH_list'])
        feats += onek_encoding_unk(atom.GetHybridization(), allowable_features['possible_hybridization_list'])
        feats += [1 if atom.GetIsAromatic() else 0]
        feats += [atom.GetMass() * 0.01]  # MolMCL stores as int tensor later; keep the same behavior
        feats += onek_encoding_unk(atom.GetValence(Chem.rdchem.ValenceType.IMPLICIT), allowable_features['possible_implicit_valence_list'])
        feats += [1 if atom.GetIdx() in acceptors else 0]
        feats += [1 if atom.GetIdx() in donors else 0]
        feats += [1 if atom.GetIdx() in acids else 0]
        feats += [1 if atom.GetIdx() in bases else 0]
        feats += [1 if atom.IsInRingSize(s) else 0 for s in [3, 4, 5, 6, 7, 8]]
        atom_features_list.append(feats)

    x = torch.tensor(np.array(atom_features_list), dtype=torch.long)

    edges_list = []
    edge_features_list = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        edge_feature = []
        edge_feature += onek_encoding_unk(bond.GetBondType(), allowable_features['possible_bonds'])
        edge_feature += onek_encoding_unk(int(bond.GetStereo()), list(range(6)))
        edge_feature += [1 if bond.GetIsConjugated() else 0]
        edge_feature += [1 if bond.IsInRing() else 0]

        edges_list.append((i, j))
        edge_features_list.append(edge_feature)
        edges_list.append((j, i))
        edge_features_list.append(edge_feature)

    if len(edges_list) > 0:
        edge_index = torch.tensor(np.array(edges_list).T, dtype=torch.long)
        edge_attr = torch.tensor(np.array(edge_features_list), dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 14), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def smiles_to_graph_molmcl_super_rich(smiles: str) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return mol_to_graph_data_obj_super_rich(mol)


ATOM_LIST = ['B','C','N','O','F','Si','P','S','Cl','As','Se','Br','Te','I','At','other']
HYBRID_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_LIST = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

def _one_hot(x, xs: List) -> List[int]:
    return [int(x == y) for y in xs]

def atom_features(atom: Chem.Atom) -> List[float]:
    symbol = atom.GetSymbol()
    symbol = symbol if symbol in ATOM_LIST[:-1] else 'other'
    feats: List[float] = []
    feats += _one_hot(symbol, ATOM_LIST)
    feats += _one_hot(atom.GetTotalDegree(), list(range(6)))
    feats.append(float(atom.GetFormalCharge()))
    feats.append(float(atom.GetNumRadicalElectrons()))
    feats += _one_hot(atom.GetHybridization(), HYBRID_LIST)
    feats.append(float(atom.GetIsAromatic()))
    return feats

def bond_features(bond: Chem.Bond) -> List[float]:
    bt = bond.GetBondType()
    feats: List[float] = []
    feats += _one_hot(bt, BOND_LIST)
    feats.append(float(bond.GetIsConjugated()))
    feats.append(float(bond.IsInRing()))
    return feats

def smiles_to_graph_simple(smiles: str) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)

    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bf = bond_features(bond)
        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_attr.append(bf)
        edge_attr.append(bf)

    if len(edge_index) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 6), dtype=torch.float32)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float32)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

# Graph featurization switch
# - 'simple': original 30/6 features used by the baseline GIN
# - 'molmcl_super_rich': 170/14 GROVER/KANO-style features (required for MolMCL released checkpoints)

def smiles_to_graph(smiles: str, graph_feat_type: str = "molmcl_super_rich") -> Data:
    if str(graph_feat_type).lower() in ["simple", "baseline", "old"]:
        return smiles_to_graph_simple(smiles)
    if str(graph_feat_type).lower() in ["molmcl_super_rich", "super_rich", "molmcl"]:
        return smiles_to_graph_molmcl_super_rich(smiles)
    raise ValueError(f"Unknown graph_feat_type: {graph_feat_type}")

# ----------------------- SciBERT pipeline (unchanged) -----------------------

def generate_scibert_deepseek_embeddings(
    df: pd.DataFrame,
    dataset_name: str,
    output_dir: str,
    smiles_col: str,
    *,
    scibert_path: str,
    deepseek_model: str,
    deepseek_base_url: str,
    device: str,
    truncate_dim: int = 0,
    normalize: bool = True,
    resume: bool = True,
    save_every: int = 10,
    max_mols: Optional[int] = None,
) -> Tuple[torch.Tensor, List[int]]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cleaned_csv = out_dir / f"{dataset_name}_cleaned_for_text.csv"
    sdf_path = out_dir / f"{dataset_name}_all.sdf"
    json_path = out_dir / f"{dataset_name}_deepseek_text.json"
    pt_path = out_dir / f"{dataset_name}_full_text_embeddings_scibert.pt"

    # Guard against reusing descriptions or a tensor in a different molecule order.
    if cleaned_csv.exists() and (pt_path.exists() or sdf_path.exists() or json_path.exists()):
        cached = pd.read_csv(cleaned_csv)["smiles"].astype(str).tolist()
        if cached != df[smiles_col].astype(str).tolist():
            raise ValueError("Molecule order changed. Use a separate processed directory for this input.")
    # Fast path: pt exists and matches df length
    if pt_path.exists() and is_valid_embedding_cache(str(pt_path), expected_n=len(df)):
        print(f"  ✓ Found cached SciBERT embeddings: {pt_path}")
        try:
            return torch.load(pt_path, map_location="cpu", weights_only=False), list(range(len(df)))
        except TypeError:
            return torch.load(pt_path, map_location="cpu"), list(range(len(df)))

    # Always write cleaned smiles CSV for reproducibility
    pd.DataFrame({"smiles": df[smiles_col].astype(str).tolist()}).to_csv(cleaned_csv, index=False)

    scripts_dir = Path(__file__).parent / "user_text_scripts"
    tomol_script = scripts_dir / "tomol.py"
    sdf_script = scripts_dir / "sdf_to_deepseek_desc2.py"
    if not tomol_script.exists() or not sdf_script.exists():
        raise FileNotFoundError(f"Missing user text scripts under: {scripts_dir}")

    # Ensure SDF exists
    if not sdf_path.exists():
        print("  > Step 1/2: Converting SMILES CSV -> SDF (Mol)...")
        _run_subprocess([
            sys.executable, str(tomol_script),
            "--csv", str(cleaned_csv),
            "--smiles_col", "smiles",
            "--output_sdf", str(sdf_path),
            "--name_prefix", "mol_",
        ])
    else:
        print(f"  ✓ Found cached SDF: {sdf_path}")

    kept_idx = _extract_kept_indices_from_sdf(sdf_path, name_prefix="mol_", expected_df_len=len(df))
    expected_n = len(kept_idx)

    if kept_idx != list(range(len(df))):
        raise ValueError("SDF molecule IDs differ from the cleaned input order")

    # Cache check again using expected_n
    if pt_path.exists() and is_valid_embedding_cache(str(pt_path), expected_n=expected_n):
        print(f"  ✓ Found cached SciBERT embeddings (aligned to SDF): {pt_path}")
        try:
            return torch.load(pt_path, map_location="cpu", weights_only=False), kept_idx
        except TypeError:
            return torch.load(pt_path, map_location="cpu"), kept_idx

    print("  > Step 2/2: DeepSeek description + SciBERT embedding...")
    cmd = [
        sys.executable, str(sdf_script),
        "--input_sdf", str(sdf_path),
        "--output_json", str(json_path),
        "--output_pt", str(pt_path),
        "--scibert_path", str(scibert_path),
        "--deepseek_model", str(deepseek_model),
        "--deepseek_base_url", str(deepseek_base_url),
        "--device", str(device),
        "--save_every", str(save_every),
    ]
    if resume:
        cmd.append("--resume")
    if truncate_dim and int(truncate_dim) > 0:
        cmd += ["--truncate_dim", str(int(truncate_dim))]
    if normalize:
        cmd.append("--normalize")
    if max_mols is not None:
        cmd += ["--max_mols", str(int(max_mols))]

    _run_subprocess(cmd)

    try:
        embeds = torch.load(pt_path, map_location="cpu", weights_only=False)
    except TypeError:
        embeds = torch.load(pt_path, map_location="cpu")
    return embeds, kept_idx


# ----------------------- generic HF text backbones -----------------------

DEFAULT_HF_MODEL_NAMES = {
    "bert": "google-bert/bert-base-uncased",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "llama": "meta-llama/Meta-Llama-3-8B",
    "pubmedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
    "biolinkbert": "michiyasunaga/BioLinkBERT-base",
    "molformer": "ibm-research/MoLFormer-XL-both-10pct",
    "chemberta2": "DeepChem/ChemBERTa-77M-MLM",
    "chemberta2_mlm": "DeepChem/ChemBERTa-77M-MLM",
}

MOLECULE_STRING_MODEL_TYPES = {"molformer", "chemberta2", "chemberta2_mlm"}
CLS_POOL_MODEL_TYPES = set()
LAST_TOKEN_POOL_MODEL_TYPES = set()
NORMALIZE_HF_MODEL_TYPES = set()

def _load_texts_for_hf_backbone(df: pd.DataFrame, dataset_name: str, output_dir: str, smiles_col: str) -> List[str]:
    """
    For BERT/QWEN/LLAMA, always encode cached DeepSeek descriptions.
    Never fall back to raw SMILES here, so text backbone comparisons stay aligned
    with the description-based text modality.
    """
    json_path = Path(output_dir) / f"{dataset_name}_deepseek_text.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"DeepSeek description cache not found: {json_path}. "
            f"Please generate the DeepSeek descriptions first (for example via the SciBERT pipeline) "
            f"before running --model bert/qwen/llama."
        )

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as e:
        raise RuntimeError(
            f"Failed to parse cached DeepSeek text JSON ({json_path}): {e}. "
            f"Please fix/regenerate the cache instead of falling back to SMILES."
        ) from e

    def _extract_text(item) -> str:
        if isinstance(item, str):
            return item
        if isinstance(item, dict):
            return str(
                item.get("description")
                or item.get("text")
                or item.get("desc")
                or item.get("content")
                or item.get("deepseek_text")
                or ""
            )
        return str(item)

    texts: List[str]
    if isinstance(payload, list):
        texts = [_extract_text(item) for item in payload]
    elif isinstance(payload, dict):
        if "records" in payload and isinstance(payload["records"], list):
            texts = [_extract_text(item) for item in payload["records"]]
        else:
            texts = [_extract_text(item) for _, item in sorted(payload.items(), key=lambda kv: str(kv[0]))]
    else:
        raise RuntimeError(
            f"Unsupported DeepSeek cache format in {json_path}: {type(payload)}"
        )

    if len(texts) != len(df):
        raise RuntimeError(
            f"DeepSeek description count mismatch for {dataset_name}: cache has {len(texts)} texts, "
            f"but cleaned dataframe has {len(df)} rows. Please regenerate the cache so it matches the processed dataset."
        )

    print(f"  ✓ Using cached DeepSeek descriptions: {json_path}")
    return texts

def _mean_pool_hidden(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    masked = last_hidden_state * mask
    denom = mask.sum(dim=1).clamp(min=1.0)
    return masked.sum(dim=1) / denom

def _load_torch_any(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")

def _partial_embedding_path(output_pt: str) -> str:
    root, ext = os.path.splitext(output_pt)
    return f"{root}.partial{ext or '.pt'}"

def _load_hf_partial_cache(
    partial_pt: str,
    *,
    expected_n: int,
    model_type: str,
    model_name_or_path: str,
    max_length: int,
) -> Optional[torch.Tensor]:
    if not os.path.exists(partial_pt):
        return None
    try:
        payload = _load_torch_any(partial_pt)
    except Exception as exc:
        print(f"  [WARN] Ignoring unreadable partial cache: {partial_pt} ({exc})")
        return None

    if torch.is_tensor(payload):
        cached = payload
    elif isinstance(payload, dict):
        meta = payload.get("meta", {}) if isinstance(payload.get("meta", {}), dict) else {}
        if int(meta.get("expected_n", expected_n)) != int(expected_n):
            print(f"  [WARN] Ignoring partial cache with mismatched row count: {partial_pt}")
            return None
        if str(meta.get("model_type", model_type)).lower() != str(model_type).lower():
            print(f"  [WARN] Ignoring partial cache with mismatched model type: {partial_pt}")
            return None
        if str(meta.get("model_name_or_path", model_name_or_path)) != str(model_name_or_path):
            print(f"  [WARN] Ignoring partial cache with mismatched model path: {partial_pt}")
            return None
        if int(meta.get("max_length", max_length)) != int(max_length):
            print(f"  [WARN] Ignoring partial cache with mismatched max_length: {partial_pt}")
            return None
        cached = payload.get("embeddings", None)
    else:
        print(f"  [WARN] Ignoring invalid partial cache: {partial_pt}")
        return None

    if not torch.is_tensor(cached) or cached.ndim != 2:
        print(f"  [WARN] Ignoring invalid partial tensor: {partial_pt}")
        return None
    if int(cached.shape[0]) <= 0 or int(cached.shape[0]) > int(expected_n):
        print(f"  [WARN] Ignoring partial tensor with invalid rows: {partial_pt}")
        return None
    try:
        nonzero_rows = int((cached.abs().sum(dim=1) > 0).sum().item())
        if nonzero_rows != int(cached.shape[0]):
            print(f"  [WARN] Ignoring partial tensor with zero rows: {partial_pt}")
            return None
    except Exception:
        return None
    return cached.float().cpu()

def _save_hf_partial_cache(
    partial_pt: str,
    embeddings: torch.Tensor,
    *,
    expected_n: int,
    model_type: str,
    model_name_or_path: str,
    max_length: int,
) -> None:
    payload = {
        "embeddings": embeddings.detach().float().cpu(),
        "meta": {
            "expected_n": int(expected_n),
            "completed_n": int(embeddings.shape[0]),
            "model_type": str(model_type),
            "model_name_or_path": str(model_name_or_path),
            "max_length": int(max_length),
        },
    }
    tmp_pt = f"{partial_pt}.tmp"
    torch.save(payload, tmp_pt)
    os.replace(tmp_pt, partial_pt)

def generate_hf_text_embeddings(
    texts: List[str],
    output_pt: str,
    *,
    model_type: str,
    model_path: Optional[str] = None,
    device: str = "cpu",
    batch_size: int = 4,
    max_length: int = 512,
    trust_remote_code: bool = False,
    resume: bool = True,
    save_every: int = 10,
    save_token_output_pt: Optional[str] = None,
) -> torch.Tensor:
    expected_n = len(texts)
    token_cache_ok = (
        bool(save_token_output_pt)
        and os.path.exists(str(save_token_output_pt))
        and is_valid_embedding_cache(str(save_token_output_pt), expected_n=expected_n)
    )
    if (
        os.path.exists(output_pt)
        and is_valid_embedding_cache(output_pt, expected_n=expected_n)
        and (not save_token_output_pt or token_cache_ok)
    ):
        print(f"  ✓ Found cached {model_type.upper()} embeddings: {output_pt}")
        return _load_torch_any(output_pt)
    if save_token_output_pt and not token_cache_ok:
        # Pooled partial resume cannot reconstruct prior rows for the token tensor.
        resume = False

    model_name_or_path = model_path if model_path else DEFAULT_HF_MODEL_NAMES[model_type]
    partial_pt = _partial_embedding_path(output_pt)
    all_embeds: List[torch.Tensor] = []
    start_index = 0
    if resume:
        partial = _load_hf_partial_cache(
            partial_pt,
            expected_n=expected_n,
            model_type=model_type,
            model_name_or_path=model_name_or_path,
            max_length=max_length,
        )
        if partial is not None:
            start_index = int(partial.shape[0])
            all_embeds.append(partial)
            print(f"  > Resuming {model_type.upper()} embeddings from {partial_pt}: {start_index}/{expected_n} rows done")
            if start_index == expected_n:
                torch.save(partial, output_pt)
                try:
                    os.remove(partial_pt)
                except OSError:
                    pass
                print(f"  ✓ Recovered complete {model_type.upper()} embeddings: {tuple(partial.shape)} -> {output_pt}")
                return partial
    print(f"  > Loading {model_type.upper()} backbone from: {model_name_or_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=trust_remote_code)
    if model_type in LAST_TOKEN_POOL_MODEL_TYPES:
        tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    model_kwargs = {"trust_remote_code": trust_remote_code}
    if device == "cuda" and model_type in {"qwen", "llama"}:
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModel.from_pretrained(model_name_or_path, **model_kwargs)
    model.to(device)
    model.eval()

    with torch.no_grad():
        batch_starts = range(start_index, expected_n, batch_size)
        all_token_embeds: List[torch.Tensor] = []
        for batch_idx, start in enumerate(tqdm(batch_starts, desc=f"Encoding {model_type} texts"), start=1):
            batch_texts = texts[start:start + batch_size]
            enc = tokenizer(
                batch_texts,
                padding="max_length" if save_token_output_pt else True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            outputs = model(**enc)

            if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
                hidden = outputs.last_hidden_state
                if model_type in LAST_TOKEN_POOL_MODEL_TYPES:
                    token_positions = torch.arange(
                        hidden.shape[1],
                        device=hidden.device,
                    ).unsqueeze(0)
                    last_indices = (enc["attention_mask"] * token_positions).max(dim=1).values.long()
                    pooled = hidden[
                        torch.arange(hidden.shape[0], device=hidden.device),
                        last_indices,
                    ]
                elif model_type in CLS_POOL_MODEL_TYPES:
                    pooled = hidden[:, 0]
                else:
                    pooled = _mean_pool_hidden(hidden, enc["attention_mask"])
            elif isinstance(outputs, (tuple, list)) and len(outputs) > 0:
                hidden = outputs[0]
                if model_type in LAST_TOKEN_POOL_MODEL_TYPES:
                    token_positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
                    last_indices = (enc["attention_mask"] * token_positions).max(dim=1).values.long()
                    pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last_indices]
                elif model_type in CLS_POOL_MODEL_TYPES:
                    pooled = hidden[:, 0]
                else:
                    pooled = _mean_pool_hidden(hidden, enc["attention_mask"])
            else:
                raise RuntimeError(f"Unsupported output type for {model_type}: {type(outputs)}")

            if model_type in NORMALIZE_HF_MODEL_TYPES:
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)

            all_embeds.append(pooled.detach().float().cpu())
            if save_token_output_pt:
                token_mask = enc["attention_mask"].unsqueeze(-1).to(dtype=hidden.dtype)
                all_token_embeds.append((hidden * token_mask).detach().float().cpu())
            completed = min(start + len(batch_texts), expected_n)
            if resume and int(save_every) > 0:
                should_save = (batch_idx % int(save_every) == 0) or (completed == expected_n)
                if should_save:
                    _save_hf_partial_cache(
                        partial_pt,
                        torch.cat(all_embeds, dim=0),
                        expected_n=expected_n,
                        model_type=model_type,
                        model_name_or_path=model_name_or_path,
                        max_length=max_length,
                    )

    embeds = torch.cat(all_embeds, dim=0)
    if save_token_output_pt:
        token_embeds = torch.cat(all_token_embeds, dim=0)
        torch.save(token_embeds, save_token_output_pt)
        print(f"  Saved {model_type.upper()} token embeddings: {tuple(token_embeds.shape)} -> {save_token_output_pt}")
    torch.save(embeds, output_pt)
    if os.path.exists(partial_pt):
        try:
            os.remove(partial_pt)
        except OSError:
            pass
    print(f"  ✓ Saved {model_type.upper()} embeddings: {tuple(embeds.shape)} → {output_pt}")
    return embeds

# ----------------------- main processing -----------------------

def process_dataset(dataset_name: str, model_type: str, *, text_opts: Optional[Dict] = None, graph_feat_type: str = "molmcl_super_rich") -> Tuple[str, str]:
    dataset_name = dataset_name.lower()
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Supported: {list(DATASET_CONFIGS.keys())}")

    cfg = DATASET_CONFIGS[dataset_name]
    file_path = cfg["file"]
    smiles_col = cfg["smiles_col"]
    task_type = str(cfg["task_type"]).lower()

    output_dir = f"processed_{dataset_name}"
    os.makedirs(output_dir, exist_ok=True)

    print(f"📂 Loading dataset: {file_path}")
    df = pd.read_csv(file_path)
    print(f"✓ Dataset loaded successfully: {len(df)} samples")

    # Match the released cohort before paying for descriptions. The extra
    # rows in the raw ClinTox and ToxCast files are absent from the split.
    reference = Path(__file__).resolve().parents[1] / "configs" / "scaffold_splits.json"
    spec = json.loads(reference.read_text(encoding="utf-8")).get(dataset_name, {})
    if dataset_name == "tox21":
        df[smiles_col] = df[smiles_col].str.replace("[AlH3]", "[Al]", regex=False)
    if len(df) == spec.get("raw_rows"):
        sequence = "\n".join(df[smiles_col].astype(str)).encode()
        if hashlib.sha256(sequence).hexdigest() != spec["raw_smiles_sha256"]:
            raise ValueError(f"{dataset_name}: molecule order differs from the reference raw file")
        df = df.drop(index=spec["excluded_raw_rows"])

    # ---- clean ----
    print("🔄 Cleaning dataset...")
    valid_rows = []
    if task_type == "multitask":
        for _, row in df.iterrows():
            smi = row.get(smiles_col, None)
            if not isinstance(smi, str) or not smi.strip():
                continue
            if Chem.MolFromSmiles(smi) is None:
                continue
            valid_rows.append(row)
    else:
        label_col = cfg.get("label_col", None)
        if label_col is None:
            raise KeyError(f"Single-task dataset '{dataset_name}' missing 'label_col' in DATASET_CONFIGS.")
        for _, row in df.iterrows():
            smi = row.get(smiles_col, None)
            if not isinstance(smi, str) or not smi.strip():
                continue
            if Chem.MolFromSmiles(smi) is None:
                continue
            y = row.get(label_col, None)
            if pd.isna(y):
                continue
            valid_rows.append(row)

    df_clean = pd.DataFrame(valid_rows).reset_index(drop=True)
    if spec and len(df_clean) != spec["source_rows"]:
        raise ValueError(f"{dataset_name}: expected {spec['source_rows']} cleaned molecules, found {len(df_clean)}")
    print(f"✓ Data cleaning completed: {len(df)} → {len(df_clean)} valid samples")

    # ---- embeddings ----
    _ = get_optimal_device()
    print("\n============================================================")
    print(f"🔄 Processing model: {model_type.upper()}")
    print("============================================================\n")
    print(f"== Processing {dataset_name.upper()} complete dataset (using {model_type.upper()}): {len(df_clean)} samples ==")
    print(f"   Task type: {task_type}")

    if model_type == "scibert":
        print("  > Using user text encoding pipeline (SMILES -> SDF -> DeepSeek -> SciBERT)...")
        opts = text_opts or {}
        scibert_opts = {
            "scibert_path": opts.get("scibert_path"),
            "deepseek_model": opts.get("deepseek_model"),
            "deepseek_base_url": opts.get("deepseek_base_url"),
            "device": opts.get("device", "cuda" if torch.cuda.is_available() else "cpu"),
            "truncate_dim": int(opts.get("truncate_dim", 0)),
            "normalize": bool(opts.get("normalize", True)),
            "resume": bool(opts.get("resume", True)),
            "save_every": int(opts.get("save_every", 10)),
        }
        embeds, kept_idx = generate_scibert_deepseek_embeddings(
            df=df_clean,
            dataset_name=dataset_name,
            output_dir=output_dir,
            smiles_col=smiles_col,
            **scibert_opts,
        )
        if kept_idx != list(range(len(df_clean))) or len(embeds) != len(df_clean):
            raise ValueError("The SDF, cleaned rows and SciBERT embeddings must have the same order and length")
    else:
        opts = text_opts or {}
        if model_type in MOLECULE_STRING_MODEL_TYPES:
            texts = df_clean[smiles_col].astype(str).tolist()
        else:
            texts = _load_texts_for_hf_backbone(df_clean, dataset_name, output_dir, smiles_col)
        model_path = opts.get(f"{model_type}_path", None)
        embed_path = os.path.join(output_dir, f"{dataset_name}_full_text_embeddings_{model_type}.pt")
        token_embed_path = None
        if bool(opts.get("save_token_embeddings", False)):
            token_embed_path = os.path.join(output_dir, f"{dataset_name}_full_text_token_embeddings_{model_type}.pt")
        embeds = generate_hf_text_embeddings(
            texts=texts,
            output_pt=embed_path,
            model_type=model_type,
            model_path=model_path,
            device=opts.get("device", "cuda" if torch.cuda.is_available() else "cpu"),
            batch_size=int(opts.get("batch_size", 4)),
            max_length=int(opts.get("max_length", 512)),
            trust_remote_code=bool(opts.get("trust_remote_code", model_type in {"qwen", "molformer"})),
            resume=bool(opts.get("resume", True)),
            save_every=int(opts.get("save_every", 10)),
            save_token_output_pt=token_embed_path,
        )

    # ---- graphs + labels ----
    print("  > Building molecular graphs (with labels)...")
    graphs: List[Data] = []
    smiles_list = df_clean[smiles_col].astype(str).tolist()

    if task_type == "multitask":
        label_mode = cfg.get("label_cols", "AUTO_ALL_EXCEPT_SMILES")

        if label_mode == "CANONICAL":
            label_cols = _pick_canonical_cols(df_clean, dataset_name)
            if len(label_cols) == 0:
                # fallback to auto
                label_cols = _detect_task_cols_auto_all_except_smiles(df_clean, smiles_col=smiles_col)
        elif label_mode == "AUTO_ALL_EXCEPT_SMILES":
            label_cols = _detect_task_cols_auto_all_except_smiles(df_clean, smiles_col=smiles_col)
        else:
            # explicit list
            label_cols = list(label_mode) if isinstance(label_mode, (list, tuple)) else _detect_task_cols_auto_all_except_smiles(df_clean, smiles_col=smiles_col)

        if len(label_cols) == 0:
            raise ValueError(f"No multitask label columns detected for dataset {dataset_name}. Please check CSV headers.")

        # normalize labels
        df_clean[label_cols] = df_clean[label_cols].map(_norm_label) if hasattr(pd.DataFrame, "map") else df_clean[label_cols].applymap(_norm_label)  # compat

        label_matrix = df_clean[label_cols].to_numpy(dtype=np.float32, copy=True)
        label_matrix = np.where(np.isfinite(label_matrix), label_matrix, -1.0)

        # drop samples with all -1 (multi logic)
        keep_mask = ~(np.all(label_matrix == -1.0, axis=1))
        if not np.all(keep_mask):
            dropped = int((~keep_mask).sum())
            print(f"  [WARN] Dropping {dropped} samples with all labels == -1.")
            label_matrix = label_matrix[keep_mask]
            smiles_list = [s for s, k in zip(smiles_list, keep_mask.tolist()) if k]
            embeds = embeds[torch.tensor(keep_mask, dtype=torch.bool)]

        print(f"    Multi-task labels: {len(label_cols)} tasks")

        for i, smi in tqdm(list(enumerate(smiles_list)), desc="Building molecular graphs"):
            g = smiles_to_graph(smi, graph_feat_type=graph_feat_type)
            g.y = torch.tensor(label_matrix[i], dtype=torch.float32)  # [T]
            g.graph_id = torch.tensor(i, dtype=torch.long)  # align to embedding row
            graphs.append(g)
    else:
        label_col = cfg.get("label_col", None)
        if label_col is None:
            raise KeyError(f"Single-task dataset '{dataset_name}' missing 'label_col'.")
        labels_list = df_clean[label_col].tolist()
        for i, (smi, y) in tqdm(list(enumerate(zip(smiles_list, labels_list))), desc="Building molecular graphs"):
            g = smiles_to_graph(smi, graph_feat_type=graph_feat_type)
            # classification/regression tensor
            if str(cfg["task_type"]).lower() == "classification":
                g.y = torch.tensor(float(y), dtype=torch.float32)
            else:
                g.y = torch.tensor(float(y), dtype=torch.float32)
            g.graph_id = torch.tensor(i, dtype=torch.long)
            graphs.append(g)

    pd.DataFrame({"smiles": smiles_list}).to_csv(
        Path(output_dir) / f"{dataset_name}_cleaned_for_text.csv", index=False)
    graph_suffix = str(graph_feat_type).lower()
    graphs_path = os.path.join(output_dir, f"{dataset_name}_full_graphs_{graph_suffix}.pt")
    torch.save(graphs, graphs_path)
    print(f"  ✓ Graph data: {len(graphs)} graphs → {graphs_path}")

    embed_path = os.path.join(output_dir, f"{dataset_name}_full_text_embeddings_{model_type}.pt")
    torch.save(embeds, embed_path)
    print(f"  ✓ {model_type.upper()} embeddings: {tuple(embeds.shape)} → {embed_path}")

    print(f"✅ {model_type.upper()} processing completed!")
    return graphs_path, embed_path


def main():
    parser = argparse.ArgumentParser(description="Process raw dataset and generate graph/text embeddings")
    parser.add_argument("--dataset", type=str, required=True, help=f"Dataset name: {list(DATASET_CONFIGS.keys())}")
    parser.add_argument(
        "--model",
        type=str,
        default="scibert",
        choices=[
            "bert",
            "llama",
            "qwen",
            "scibert",
            "pubmedbert",
            "biolinkbert",
            "molformer",
            "chemberta2",
            "chemberta2_mlm",
            "all",
        ],
    )
    parser.add_argument("--scibert_path", type=str, default=os.getenv("SCIBERT_PATH", "./scibert"))
    parser.add_argument("--bert_path", type=str, default=os.getenv("BERT_PATH", None))
    parser.add_argument("--qwen_path", type=str, default=os.getenv("QWEN_PATH", None))
    parser.add_argument("--llama_path", type=str, default=os.getenv("LLAMA_PATH", None))
    parser.add_argument("--pubmedbert_path", type=str, default=os.getenv("PUBMEDBERT_PATH", None))
    parser.add_argument("--biolinkbert_path", type=str, default=os.getenv("BIOLINKBERT_PATH", None))
    parser.add_argument("--molformer_path", type=str, default=os.getenv("MOLFORMER_PATH", None))
    parser.add_argument("--chemberta2_path", type=str, default=os.getenv("CHEMBERTA2_PATH", None))
    parser.add_argument("--hf_batch_size", type=int, default=4)
    parser.add_argument("--hf_max_length", type=int, default=512)
    parser.add_argument("--deepseek_model", type=str, default=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    parser.add_argument("--deepseek_base_url", type=str, default=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    parser.add_argument("--truncate_dim", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--no_resume", action="store_true", help="Disable partial embedding resume cache")
    parser.add_argument("--save_token_embeddings", action="store_true", help="Also save fixed-length token hidden states for token-level cross-attention ablations")
    parser.add_argument("--graph_feat_type", type=str, default="molmcl_super_rich", choices=["molmcl_super_rich", "simple"], help="Graph feature type: molmcl_super_rich (170/14, for MolMCL checkpoints) or simple (30/6, baseline)")
    args = parser.parse_args()

    model_types = ["bert", "llama", "qwen"] if args.model == "all" else [args.model]

    text_opts = {
        "scibert_path": args.scibert_path,
        "bert_path": args.bert_path,
        "qwen_path": args.qwen_path,
        "llama_path": args.llama_path,
        "pubmedbert_path": args.pubmedbert_path,
        "biolinkbert_path": args.biolinkbert_path,
        "molformer_path": args.molformer_path,
        "chemberta2_path": args.chemberta2_path,
        "chemberta2_mlm_path": args.chemberta2_path,
        "deepseek_model": args.deepseek_model,
        "deepseek_base_url": args.deepseek_base_url,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "truncate_dim": int(args.truncate_dim),
        "normalize": True,
        "resume": not bool(args.no_resume),
        "save_every": int(args.save_every),
        "save_token_embeddings": bool(args.save_token_embeddings),
        "batch_size": int(args.hf_batch_size),
        "max_length": int(args.hf_max_length),
    }

    print(f"\n🚀 Starting dataset processing: {args.dataset.upper()}")
    print(f"📋 Model types: {', '.join([m.upper() for m in model_types])}")
    print("📋 Preparing aligned features before applying the fixed partition")

    for mt in model_types:
        process_dataset(args.dataset, mt, text_opts=text_opts, graph_feat_type=args.graph_feat_type)

    print(f"\n🎉 {args.dataset.upper()} dataset processing completed!")
    print(f"📁 Output directory: processed_{args.dataset.lower()}/")


if __name__ == "__main__":
    main()
