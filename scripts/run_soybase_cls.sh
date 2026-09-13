#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GENO="${GENO:-$ROOT/data/soybase/geno-big.parquet}"
PHENO="${PHENO:-$ROOT/data/soybase/pheno_selected.parquet}"
GPU="${GPU:-0}"

python -m bimsgp.train --config "$ROOT/configs/soybase_classification.json" \
  --format parquet --geno "$GENO" --pheno "$PHENO" --id-col acid \
  --task classification --trait FC --label-map '{"W":0,"P":1}' \
  --gpu "$GPU" --amp --outdir "$ROOT/outputs/soybase_FC"

python -m bimsgp.train --config "$ROOT/configs/soybase_classification.json" \
  --format parquet --geno "$GENO" --pheno "$PHENO" --id-col acid \
  --task classification --trait P_DENS --label-map '{"Ssp":0,"N":1}' \
  --gpu "$GPU" --amp --outdir "$ROOT/outputs/soybase_P_DENS"

python -m bimsgp.train --config "$ROOT/configs/soybase_classification.json" \
  --format parquet --geno "$GENO" --pheno "$PHENO" --id-col acid \
  --task classification --trait POD --label-map '{"Tn":0,"Br":1,"Bl":2}' \
  --gpu "$GPU" --amp --outdir "$ROOT/outputs/soybase_POD"

python -m bimsgp.train --config "$ROOT/configs/soybase_classification.json" \
  --format parquet --geno "$GENO" --pheno "$PHENO" --id-col acid \
  --task classification --trait ST --label-map '{"N":0,"S":1,"D":2}' \
  --gpu "$GPU" --amp --outdir "$ROOT/outputs/soybase_ST"
