#!/usr/bin/env python3
"""Write 10-fold test-set assignments (seed=42) for a genotype table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimsgp.data import encode_labels, load_joined_table, load_wheat2000_rdata
from bimsgp.folds import assignments_from_kfold, save_assignments


def main():

    p = argparse.ArgumentParser()
    p.add_argument("--format", choices=["csv", "parquet", "rdata"], required=True)
    p.add_argument("--geno", required=True)
    p.add_argument("--pheno", default=None)
    p.add_argument("--trait", required=True)
    p.add_argument("--id-col", default="ID")
    p.add_argument("--label-map", default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    stratified = args.label_map is not None
    if args.format == "rdata":
        X, y, ids = load_wheat2000_rdata(args.geno, args.trait)
        y_use = y.reshape(-1)
    else:
        y_map = json.loads(args.label_map) if args.label_map else None
        X, y, ids = load_joined_table(
            args.geno,
            args.pheno,
            args.trait,
            args.id_col,
            numeric_y=not stratified,
            keep_labels=list(y_map.keys()) if y_map else None,
        )
        y_use = encode_labels(y.reshape(-1), y_map) if y_map else y.reshape(-1)

    df = assignments_from_kfold(ids, y=y_use if stratified else None, stratified=stratified)
    save_assignments(df, args.out)
    print(f"Wrote {args.out}  n={len(df)}  folds={sorted(df['fold'].unique().tolist())}")


if __name__ == "__main__":
    main()
