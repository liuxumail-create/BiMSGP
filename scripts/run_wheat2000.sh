#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RDATA="${RDATA:-$ROOT/data/wheat2000/wheat_GS_v2.RData}"
GPU="${GPU:-0}"

for trait in GH GL GP GW PHT SDS TKW TW; do
  python -m bimsgp.train \
    --config "$ROOT/configs/wheat2000.json" \
    --format rdata \
    --geno "$RDATA" \
    --trait "$trait" \
    --gpu "$GPU" \
    --amp \
    --outdir "$ROOT/outputs/wheat2000_${trait}"
done
