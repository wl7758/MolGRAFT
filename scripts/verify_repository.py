#!/usr/bin/env python
"""Static release checks for the local MolGRAFT repository candidate."""

from __future__ import annotations

import ast
import hashlib
import json
import py_compile
import re
import sys
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = [
    "README.md",
    "environment.yml",
    "requirements.txt",
    "requirements-tested.txt",
    "main/main.py",
    "main/main_multitask.py",
    "models/proto_gin_text_model.py",
    "models/proto_gin_text_model_multitask.py",
    "models/molmcl_graph_encoder.py",
    "assets/model_workflow.png",
    "core/audit.py",
    "core/layer_aggregation.py",
    "models/readout.py",
    "models/atom_readout.py",
    "models/structural_prototype.py",
    "models/token_attention.py",
    "data_processing/scaffold_split.py",
    "configs/scaffold_splits.json",
    "scripts/download_datasets.py",
    "scripts/prepare_splits.py",
    "data/process_raw_datasets.py",
    "data/user_text_scripts/tomol.py",
    "data/user_text_scripts/sdf_to_deepseek_desc2.py",
    "data_processing/loaddata_unified.py",
    "data_processing/loaddata_multitask.py",
    "scripts/setup_environment.ps1",
    "configs/config_classification.yaml",
    "configs/config_regression_best.yaml",
    "configs/config_multitask_full_aux03.yaml",
]
CONFIGS = [
    "configs/config_classification.yaml",
    "configs/config_regression_best.yaml",
    "configs/config_multitask_full_aux03.yaml",
]
CHECKPOINT_SHA256 = "35e293c53f9fd78be91a1d16de39dd3ebf9be2bd4c3625d2eb918a55f8925971"
FORBIDDEN_DIRS = {"runs", "outputs", "reports", "hf_cache", "hf_models", "__pycache__"}
FORBIDDEN_SUFFIXES = {".log", ".csv", ".sdf"}


def fail(message: str) -> None:
    print(f"[FAIL] {message}")
    raise SystemExit(1)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_registry(filename: str, name: str):
    """Read a literal from a script without importing the training dependencies."""
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if isinstance(target, ast.Name) and target.id == name:
                return ast.literal_eval(node.value)
    fail(f"Missing {name} in {filename}")


def check_datasets(splits: dict) -> None:
    downloads = read_registry("scripts/download_datasets.py", "DATASETS")
    inputs = read_registry("data/process_raw_datasets.py", "DATASET_CONFIGS")
    if set(downloads) != set(splits) or set(inputs) != set(splits):
        fail("Download, preprocessing and split datasets differ")
    for name, spec in inputs.items():
        if downloads[name]["filename"] != spec["file"]:
            fail(f"Raw filename mismatch for {name}")

    multi = {d for d in inputs if inputs[d]["task_type"] == "multitask"}
    regression = {d for d in inputs if inputs[d]["task_type"] == "regression"}
    classification = set(inputs) - regression
    if read_registry("main/main.py", "MULTITASK_DATASETS") != multi:
        fail("Training and preprocessing disagree on multiple-endpoint datasets")
    if read_registry("main/main.py", "REGRESSION_DATASETS") != regression:
        fail("Training and preprocessing disagree on regression datasets")
    if set(read_registry("main/main_multitask.py", "DATASET_SPECS")) != classification:
        fail("Classification dataset specifications differ from preprocessing")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for task, expected in (("Classification", classification), ("Regression", regression)):
        rows = re.findall(rf"^\|\s*{task}\s*\|([^|]+)\|", readme, re.MULTILINE)
        names = [d.strip().lower() for row in rows for d in re.split(r",|<br\s*/?>", row)]
        if sorted(names) != sorted(expected):
            fail(f"README {task} datasets differ from the training inputs")
    print("[OK] Dataset lists agree across the README, data scripts, splits and training.")


def check_partitions() -> None:
    splits = json.loads((ROOT / "configs/scaffold_splits.json").read_text(encoding="utf-8"))
    expected = {"bace": 1513, "bbbp": 2039, "clintox": 1477, "tox21": 7831,
                "sider": 1427, "toxcast": 8576, "esol": 916, "freesolv": 642,
                "lipophilicity": 4200}
    if set(splits) != set(expected):
        fail("Expected the nine fixed scaffold partitions")
    check_datasets(splits)
    for dataset, count in expected.items():
        spec = splits[dataset]
        parts = [spec[part] for part in ("train", "valid", "test")]
        if not all(parts) or sorted(i for part in parts for i in part) != list(range(count)):
            fail(f"{dataset} has overlapping, missing or invalid indices")
        order = spec.get("source_order", list(range(spec["source_rows"])))
        if len(order) != count or len(set(order)) != count or min(order) < 0 or max(order) >= spec["source_rows"]:
            fail(f"Invalid source mapping for {dataset}")
    print("[OK] Nine scaffold partitions cover their cohorts exactly once.")


def main() -> int:
    missing = [name for name in EXPECTED if not (ROOT / name).is_file()]
    if missing:
        fail("Missing expected files: " + ", ".join(missing))

    check_partitions()
    for name in CONFIGS:
        with (ROOT / name).open("r", encoding="utf-8") as handle:
            parsed = yaml.safe_load(handle)
        if not isinstance(parsed, dict) or "model_args" not in parsed:
            fail(f"Invalid paper config: {name}")
        if parsed["data"].get("split_protocol") != "fixed_scaffold_v1":
            fail(f"Expected fixed scaffold indices in {name}")
        if parsed.get("data_root") != "data/aligned" or parsed["data"].get("split_strategy") != "scaffold":
            fail(f"Expected aligned features and a scaffold split in {name}")
        if not parsed["model_args"].get("enable_learnable_layer_aggregation"):
            fail(f"Missing learned layer weights in {name}")
        readout = parsed.get("readout", {})
        if not {"atom_scale", "structural_gain", "landmarks", "fingerprint_weight", "ridge"} <= set(readout):
            fail(f"Incomplete readout configuration in {name}")

    with tempfile.TemporaryDirectory() as compile_dir:
        compile_root = Path(compile_dir)
        for index, path in enumerate(ROOT.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            py_compile.compile(
                str(path),
                cfile=str(compile_root / f"source_{index}.pyc"),
                doraise=True,
            )

    checkpoint = ROOT / "checkpoint" / "zinc-gnn_best.pt"
    actual_hash = None
    if checkpoint.is_file():
        actual_hash = sha256(checkpoint)
        if actual_hash != CHECKPOINT_SHA256:
            fail(f"Checkpoint hash mismatch: {actual_hash}")
    else:
        print("[INFO] External MolMCL checkpoint not present; source-only checks continue.")

    forbidden = []
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        if any(part in FORBIDDEN_DIRS for part in relative.parts):
            forbidden.append(str(relative))
        elif path.is_file() and path.suffix.lower() in FORBIDDEN_SUFFIXES:
            forbidden.append(str(relative))
    if forbidden:
        fail("Generated/private artifacts found: " + ", ".join(forbidden[:20]))

    print(f"[OK] Repository release checks passed ({len(list(ROOT.rglob('*')))} entries).")
    if actual_hash is not None:
        print(f"[OK] Checkpoint SHA256: {actual_hash.upper()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
