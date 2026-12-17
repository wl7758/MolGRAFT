"""Deterministic, label-independent Bemis--Murcko splitting (80/10/10).

Groups are sorted by (size, first input index), descending, as in the
Hu et al. molecular pretraining split. Empty scaffolds form ONE group.
The split seed intentionally has no effect on this deterministic algorithm.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold


def split_options(config):
    cfg = config or {}
    data = cfg.get('data', {}) or {}
    strategy = str(data.get('split_strategy', cfg.get('split_strategy', 'scaffold'))).lower().strip()
    protocol = data.get('split_protocol', 'own')
    if protocol not in {'own', 'scage_official_scaffold_v1'}:
        raise ValueError(f'Unknown split_protocol: {protocol!r}')
    allowed = {'scaffold', 'random', 'auto', 'stratified', 'multilabel_iterative', 'iterative_multilabel', 'random_split', 'shuffle', 'multilabel_proxy'}
    if strategy not in allowed:
        raise ValueError(f'Unknown split_strategy: {strategy!r}')
    if data.get('split_protocol') == 'scage_official_scaffold_v1' and strategy != 'scaffold':
        raise ValueError('SCAGE Table 1 protocol requires its released scaffold indices')
    return strategy, int(data.get('split_seed', cfg.get('split_seed', 42)))


def resolve_smiles(graphs, dataset, processed_dir, config):
    """Use embedded SMILES, or explicit graph_id -> processed CSV mapping.

    Never infer raw CSV row order after molecule filtering. The cleaned CSV is
    the same graph-id indexed source used for the project's descriptor features.
    """
    data = (config or {}).get('data', {}) or {}
    path = Path(data.get('smiles_csv') or Path(processed_dir) / f'{dataset}_cleaned_for_text.csv')
    rows = None
    result = []
    ids = []
    for i, graph in enumerate(graphs):
        gid = getattr(graph, 'graph_id', None)
        gid = int(gid.item()) if hasattr(gid, 'item') else int(gid) if gid is not None else None
        smi = getattr(graph, 'smiles', None)
        if not isinstance(smi, str) or not smi.strip():
            if gid is None:
                raise ValueError(f'Scaffold split requires SMILES or an existing graph_id; row {i}')
            if rows is None:
                with path.open(encoding='utf-8-sig', newline='') as f:
                    reader = csv.DictReader(f)
                    if 'smiles' not in (reader.fieldnames or []):
                        raise ValueError(f'Missing smiles column: {path}')
                    rows = list(reader)
            if not 0 <= gid < len(rows):
                raise ValueError(f'graph_id {gid} outside SMILES CSV: {path}')
            smi = rows[gid]['smiles']
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f'Invalid SMILES at graph {i}: {smi!r}')
        if graph.num_nodes != mol.GetNumAtoms() or graph.edge_index.shape[1] != 2 * mol.GetNumBonds():
            raise ValueError(f'Graph/SMILES atom or bond count mismatch at graph {i}')
        result.append(Chem.MolToSmiles(mol))
        ids.append(gid if gid is not None else i)
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate graph IDs: cannot audit scaffold membership')
    return result, ids


def achiral_scaffold(mol):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except RuntimeError as exc:
        if 'bad bond stereo' not in str(exc):
            raise
        # RDKit can retain inconsistent double-bond stereo after pruning.
        # This split explicitly ignores stereochemistry; strip it on a copy.
        achiral = Chem.Mol(mol)
        Chem.RemoveStereochemistry(achiral)
        return MurckoScaffold.MurckoScaffoldSmiles(mol=achiral, includeChirality=False)


def scaffold_indices(smiles):
    groups = {}
    scaffolds = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f'Invalid SMILES at {i}')
        scaffold = achiral_scaffold(mol)
        scaffolds.append(scaffold)
        groups.setdefault(scaffold, []).append(i)
    ordered = sorted(groups.values(), key=lambda group: (len(group), group[0]), reverse=True)
    train, valid, test = [], [], []
    for group in ordered:
        if len(train) + len(group) <= 0.8 * len(smiles):
            train.extend(group)
        elif len(train) + len(valid) + len(group) <= 0.9 * len(smiles):
            valid.extend(group)
        else:
            test.extend(group)
    if not all((train, valid, test)):
        raise ValueError('Scaffold groups cannot produce three nonempty partitions; no random fallback')
    sets = [{scaffolds[i] for i in part} for part in (train, valid, test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    return tuple(np.asarray(p, dtype=np.int64) for p in (train, valid, test)), scaffolds


def split_and_record(graphs, dataset, processed_dir, config):
    protocol = (config.get('data', {}) or {}).get('split_protocol', 'own')
    if protocol == 'scage_official_scaffold_v1':
        frozen = Path(processed_dir) / 'official_split.json'
        if not frozen.exists():
            raise FileNotFoundError(f'SCAGE official data must be prepared first: {frozen}')
        return load_existing_partition(graphs, dataset, processed_dir, config, frozen)
    if protocol != 'own':
        raise ValueError(f'Unknown split_protocol: {protocol}')
    frozen = (config.get('data', {}) or {}).get('reuse_split_manifest')
    if frozen:
        return load_existing_partition(graphs, dataset, processed_dir, config, frozen)
    smiles, ids = resolve_smiles(graphs, dataset, processed_dir, config)
    indices, scaffolds = scaffold_indices(smiles)
    record_partition(graphs, dataset, processed_dir, config, indices, smiles, ids, scaffolds)
    return indices


def load_existing_partition(graphs, dataset, processed_dir, config, manifest):
    """Read an existing partition without generating or rewriting scaffolds."""
    path = Path(manifest).resolve()
    metadata = json.loads(path.read_text(encoding='utf-8'))
    strategy, seed = split_options(config)
    if strategy != 'scaffold' or metadata['strategy'] != strategy or metadata['requested_seed'] != seed:
        raise ValueError('Existing split protocol does not match this run')
    expected_protocol = (config.get('data', {}) or {}).get('split_protocol', 'own')
    if metadata.get('protocol', 'own') != expected_protocol:
        raise ValueError('Existing split source protocol does not match this run')
    with path.with_suffix('.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row['input_index'] = int(row['input_index'])
        row['graph_id'] = int(row['graph_id'])
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    if expected_protocol == 'scage_official_scaffold_v1':
        spec = Path(__file__).resolve().parents[1] / 'configs' / 'scaffold_splits.json'
        frozen = json.loads(spec.read_text(encoding='utf-8'))[dataset]
        if digest != frozen['membership_sha256']:
            raise ValueError(f'Split membership differs from the released partition for {dataset}')
    if digest != metadata['membership_sha256']:
        raise ValueError('Existing split membership hash mismatch')
    if sorted(r['input_index'] for r in rows) != list(range(len(graphs))):
        raise ValueError('Existing split does not partition these graphs exactly once')
    smiles, ids = resolve_smiles(graphs, dataset, processed_dir, config)
    parts = {'train': [], 'valid': [], 'test': []}
    for row in rows:
        i = row['input_index']
        if row['split'] not in parts or row['graph_id'] != ids[i] or row['smiles'] != smiles[i]:
            raise ValueError(f'Existing split molecule mismatch at input {i}')
        parts[row['split']].append(i)
    if {k: len(v) for k, v in parts.items()} != metadata['sizes']:
        raise ValueError('Existing split counts mismatch')
    config['_split_manifest'] = str(path)
    print(f'[INFO] Reusing frozen scaffold indices: {path}; sha256={digest}')
    return tuple(np.asarray(parts[k], dtype=np.int64) for k in ('train', 'valid', 'test'))


def record_partition(graphs, dataset, processed_dir, config, indices, smiles=None, ids=None, scaffolds=None):
    strategy, seed = split_options(config)
    if smiles is None:
        smiles, ids = resolve_smiles(graphs, dataset, processed_dir, config)
        scaffolds = [achiral_scaffold(Chem.MolFromSmiles(s)) for s in smiles]
    flat = [int(i) for part in indices for i in part]
    if sorted(flat) != list(range(len(graphs))):
        raise ValueError('Split must partition all input molecules exactly once')
    rows = [{'split': name, 'input_index': int(i), 'graph_id': ids[i], 'smiles': smiles[i], 'scaffold': scaffolds[i]}
            for name, part in zip(('train', 'valid', 'test'), indices) for i in part]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    data = config.get('data', {}) or {}
    folder = Path(data.get('split_manifest_dir') or Path(__file__).resolve().parents[1] / 'runs' / 'splits')
    folder.mkdir(parents=True, exist_ok=True)
    prefix = folder / f'{dataset}_{strategy}_{digest[:16]}'
    with prefix.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {'strategy': strategy, 'algorithm': 'murcko_no_chirality_size_desc_first_index_desc_v1' if strategy == 'scaffold' else 'runtime_partition',
                'fractions': [0.8, 0.1, 0.1], 'split_seed_used': strategy != 'scaffold', 'requested_seed': seed,
                'rdkit': rdBase.rdkitVersion, 'membership_sha256': digest,
                'sizes': {name: len(part) for name, part in zip(('train', 'valid', 'test'), indices)},
                'scaffold_overlap': {f'{a}_{b}': len({scaffolds[i] for i in indices[a]} & {scaffolds[i] for i in indices[b]}) for a,b in [(0,1),(0,2),(1,2)]},
                'empty_scaffold_count': scaffolds.count('')}
    prefix.with_suffix('.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    config['_split_manifest'] = str(prefix.with_suffix('.json'))
    print(f'[INFO] {strategy} split: {metadata["sizes"]}; manifest={prefix}.json')
