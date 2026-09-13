#!/usr/bin/env bash
# Reproduce Wheat599 main-table BiMSGP (d_model=64, L=1, residual on).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GENO="${GENO:-$ROOT/data/wheat599/Geno.csv}"
PHENO="${PHENO:-$ROOT/data/wheat599/Pheno.csv}"
GPU="${GPU:-0}"

for trait in trait1 trait2 trait3 trait4; do
  python -m bimsgp.train \
    --config "$ROOT/configs/wheat599.json" \
    --format csv \
    --geno "$GENO" \
    --pheno "$PHENO" \
    --id-col ID \
    --trait "$trait" \
    --gpu "$GPU" \
    --amp \
    --outdir "$ROOT/outputs/wheat599_${trait}"
done
