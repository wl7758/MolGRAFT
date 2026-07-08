#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
User text encoding pipeline (Step 1/2)

Convert a CSV file containing SMILES into a single SDF file (one molecule per record).

This script is designed to be called by data/process_raw_datasets.py.

Example:
  python tomol.py --csv processed_bace/bace_cleaned_for_text.csv --smiles_col smiles \
                  --output_sdf processed_bace/bace_all.sdf --name_prefix mol_
"""

import argparse
import math
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Input CSV path")
    parser.add_argument("--smiles_col", default="smiles", help="Column name for SMILES")
    parser.add_argument("--output_sdf", required=True, help="Output SDF path")
    parser.add_argument("--name_prefix", default="mol_", help="Prefix for molecule name (_Name)")
    parser.add_argument("--add_props", action="store_true", help="Write other CSV columns as SDF properties")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_path = Path(args.output_sdf)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    if args.smiles_col not in df.columns:
        raise KeyError(f"SMILES column '{args.smiles_col}' not found in {csv_path}. Columns={list(df.columns)}")

    writer = Chem.SDWriter(str(out_path))

    written = 0
    for idx, row in df.iterrows():
        smi = row.get(args.smiles_col, "")
        if not isinstance(smi, str) or not smi.strip():
            continue

        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue

        # Add 2D coordinates for better downstream readability (optional but harmless)
        try:
            AllChem.Compute2DCoords(mol)
        except Exception:
            pass

        mol.SetProp("_Name", f"{args.name_prefix}{idx}")

        if args.add_props:
            for col in df.columns:
                if col == args.smiles_col:
                    continue
                val = row.get(col)
                # Skip NaN
                if isinstance(val, float) and math.isnan(val):
                    continue
                if val is None:
                    continue
                mol.SetProp(str(col), str(val))

        writer.write(mol)
        written += 1

    writer.close()
    print(f"[OK] Wrote {written} molecules to {out_path}")


if __name__ == "__main__":
    main()
