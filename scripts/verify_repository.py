#!/usr/bin/env python
"""Static release checks for the local MolGRAFT repository candidate."""

from __future__ import annotations

import hashlib
import py_compile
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


def main() -> int:
    missing = [name for name in EXPECTED if not (ROOT / name).is_file()]
    if missing:
        fail("Missing expected files: " + ", ".join(missing))

    for name in CONFIGS:
        with (ROOT / name).open("r", encoding="utf-8") as handle:
            parsed = yaml.safe_load(handle)
        if not isinstance(parsed, dict) or "model_args" not in parsed:
            fail(f"Invalid paper config: {name}")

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
