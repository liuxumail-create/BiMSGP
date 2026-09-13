#!/usr/bin/env bash
# SoyBase quantitative traits. oil and R8 use L=2 / 20 epochs as in the paper.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GENO="${GENO:-$ROOT/data/soybase/geno-big.parquet}"
PHENO="${PHENO:-$ROOT/data/soybase/pheno_selected.parquet}"
GPU="${GPU:-0}"

run_one () {
  local trait="$1" layers="$2" epochs="$3"
  python -m bimsgp.train \
    --config "$ROOT/configs/soybase_regression.json" \
    --format parquet \
    --geno "$GENO" \
    --pheno "$PHENO" \
    --id-col acid \
    --trait "$trait" \
    --n-layers "$layers" \
    --epochs "$epochs" \
    --batch-size 32 \
    --decoder compact \
    --gpu "$GPU" \
    --amp \
    --outdir "$ROOT/outputs/soybase_${trait}"
}

run_one Hgt 1 100
run_one protein 1 100
run_one R1 1 100
run_one SdWgt 1 100
run_one Yield 1 100
run_one oil 2 20
run_one R8 2 20
