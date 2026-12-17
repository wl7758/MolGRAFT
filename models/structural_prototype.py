"""Training-only molecular landmarks for a residual readout in the native model."""
import csv
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors


def molecular_views(smiles, train_ids, landmarks=96, fingerprint_weight=0.25):
    if landmarks < 1 or not 0 <= fingerprint_weight <= 1:
        raise ValueError("Invalid number of templates or fingerprint weight")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    fingerprints = np.zeros((len(smiles), 2048), np.uint8)
    descriptors = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {i}")
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), fingerprints[i])
        descriptors.append((np.log1p(Descriptors.MolWt(mol)), Crippen.MolLogP(mol),
                            rdMolDescriptors.CalcTPSA(mol), Lipinski.NumHDonors(mol),
                            Lipinski.NumHAcceptors(mol), Lipinski.NumRotatableBonds(mol),
                            rdMolDescriptors.CalcFractionCSP3(mol), Lipinski.RingCount(mol),
                            rdMolDescriptors.CalcNumAromaticRings(mol),
                            sum(a.GetFormalCharge() for a in mol.GetAtoms())))
    bits = fingerprints.astype(np.float32)
    size = bits.sum(1)
    properties = np.asarray(descriptors, dtype=np.float32)
    training = np.asarray(sorted(train_ids), dtype=np.int64)
    if not training.size or not np.isfinite(properties).all():
        raise ValueError("Missing training structures or non-finite descriptors")
    properties = (properties - properties[training].mean(0)) / properties[training].std(0).clip(0.15)
    properties = properties.clip(-8, 8)

    def kernel(indices):
        overlap = bits @ bits[indices].T
        tanimoto = overlap / (size[:, None] + size[indices] - overlap).clip(1.)
        dist = ((properties[:, None] - properties[indices]) ** 2).mean(-1)
        return fingerprint_weight * tanimoto + (1.0 - fingerprint_weight) * np.exp(-0.5 * dist)

    # Pivoted Cholesky selects diverse landmarks from training structures alone.
    # Held-out inputs are transformed by the resulting map without fitting it.
    count = min(landmarks, len(training))
    remainder = np.ones(len(training), dtype=np.float32)
    selected = []
    basis = np.zeros((len(smiles), count), dtype=np.float32)
    for j in range(count):
        pivot = int(remainder.argmax())
        if remainder[pivot] < 1e-6:
            break
        member = int(training[pivot])
        values = kernel([member]).ravel() - basis[:, :j] @ basis[member, :j]
        basis[:, j] = values / np.sqrt(remainder[pivot])
        remainder = np.maximum(0., remainder - basis[training, j] ** 2)
        remainder[pivot] = 0.
        selected.append(member)
    if not selected or len(set(selected)) != len(selected):
        raise RuntimeError("Failed to select unique training templates")
    return torch.from_numpy(np.ascontiguousarray(basis[:, :len(selected)])), selected


class StructuralPrototype(torch.nn.Module):
    def __init__(self, design, outputs, train_ids, gain, ridge):
        super().__init__()
        self.register_buffer('design', design, persistent=False)
        self.register_buffer('coefficients', torch.zeros(design.shape[1], outputs))
        self.register_buffer('rms', torch.zeros(outputs))
        self.batches = []
        self.train_ids = frozenset(train_ids)
        self.gain = float(gain)
        self.ridge = float(ridge)
        if self.ridge <= 0 or not np.isfinite([self.gain, self.ridge]).all():
            raise ValueError("Invalid structural correction parameters")

    @torch.no_grad()
    def stage(self, ids, labels, logits, regression, scaling):
        ids = ids.reshape(-1).long()
        labels = labels.reshape(len(ids), -1).float()
        logits = logits.reshape(len(ids), -1).detach().float()
        if regression:
            standardize, center, spread = scaling
            if standardize:
                labels = (labels - center) / spread
            observed = labels.isfinite()
            residual = (labels - logits).clamp(-4., 4.)
        else:
            observed = (labels == 0) | (labels == 1)
            if labels.shape[1] == 1 and logits.shape[1] == 2:
                labels = torch.cat((1. - labels, labels), dim=1)
                observed = observed.expand_as(logits)
                residual = labels - logits.softmax(-1)
            else:
                residual = 2. * (labels - logits.sigmoid())
        if not labels.shape == logits.shape == observed.shape:
            raise ValueError("Label and output dimensions differ")
        self.batches.append(tuple(x.detach().clone() for x in (ids, torch.where(observed, residual, 0.), observed)))

    @torch.no_grad()
    def refresh(self):
        """Fit once per epoch, using only examples seen by the training loader."""
        if not self.batches:
            raise ValueError("No training residuals to fit")
        ids, residual, observed = map(torch.cat, zip(*self.batches, strict=True))
        self.batches.clear()
        members = ids.cpu().tolist()
        if len(members) != len(set(members)) or not self.train_ids.issuperset(members):
            raise ValueError("Structural fit received repeated or held-out graph IDs")
        design = self.design[ids]
        width = design.shape[1]
        identity = torch.eye(width, dtype=design.dtype, device=design.device)
        label_counts = observed.sum(0)
        for begin in range(0, observed.shape[1], 32):
            columns = slice(begin, begin + 32)
            mask = observed[:, columns].T
            weighted = design * mask.unsqueeze(-1)
            gram = design.T @ weighted + identity * self.ridge
            rhs = design.T @ residual[:, columns]
            self.coefficients[:, columns] = torch.linalg.solve(gram, rhs.T.unsqueeze(-1)).squeeze(-1).T
        self.rms.copy_((residual.square().sum(0) / label_counts.clamp_min(1)).sqrt())

        if not self.coefficients.isfinite().all() or not self.rms.isfinite().all():
            raise FloatingPointError("Non-finite structural fit")

    def correct(self, logits, ids):
        if self.batches:
            raise RuntimeError("Refresh the structural fit before evaluation")
        correction = self.design[ids.reshape(-1).long()] @ self.coefficients
        correction = torch.clamp(correction, -2 * self.rms, 2 * self.rms)
        return logits + self.gain * correction.reshape_as(logits).to(logits)


def build_structural_prototype(config, train_loader, outputs):
    """Use the checked split file for row identities, never for target values."""
    options = config.get("readout", {})
    gain = float(options.get("structural_gain", 0))
    if not gain:
        return None
    if not config.get("_split_manifest"):
        raise ValueError("Structural correction requires a checked scaffold split")
    with Path(config["_split_manifest"]).with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["graph_id"]))
    if [int(row["graph_id"]) for row in rows] != list(range(len(rows))):
        raise ValueError("Expected dense graph IDs for structural correction")
    train_ids = {int(row["graph_id"]) for row in rows if row["split"] == "train"}
    if train_ids != {int(g.graph_id) for g in train_loader.dataset}:
        raise ValueError("Training graph IDs differ from the split manifest")
    design, selected = molecular_views([row["smiles"] for row in rows], train_ids,
                                       int(options["landmarks"]), float(options["fingerprint_weight"]))
    print(f"[INFO] Structural correction uses {len(selected)} training templates, gain={gain}")
    return StructuralPrototype(design, outputs, train_ids, gain, options["ridge"])
