# BiMSGP

Research code for **BiMSGP: A Bidirectional Mamba-Based Model for Scalable and Accurate Genomic Prediction in Plants** (*Genes*, manuscript genes-4556645).

This package contains:

- the bidirectional Mamba model used in the paper
- training entry points with the **published 10-fold protocol**
- JSON configs for the main tables and the Wheat599 ablation
- scripts to **export exact fold assignments** (`KFold` / `StratifiedKFold`, `shuffle=True`, `random_state=42`)
- the published fold-wise metrics used for the paired statistical tests

A patent application related to BiMSGP has been filed and accepted for examination. **The filing does not restrict academic use or independent reproduction of this research implementation.**

## Cross-validation protocol (please read)

The published numbers used this protocol:

1. `sklearn.model_selection.KFold(n_splits=10, shuffle=True, random_state=42)` for regression (same splits for BiMSGP and the linear/CNN baselines on a given table). SoyBase classification used `StratifiedKFold` with the same seed.
2. Neural-network models scored the **held-out test fold every epoch** and kept the checkpoint with the best test PCC (regression) or balanced accuracy (classification).
3. **No inner validation split** was created. Main-table hyperparameters were fixed in advance; epoch selection still used the test partition.

That is **not nested CV** and can be optimistic. The code default reproduces the paper. For a nested check, pass `--val-frac 0.1` so epoch selection uses a subset of the training fold only.

## Install

```bash
# GPU + official Mamba kernels
pip install -r requirements.txt
pip install mamba-ssm causal-conv1d --no-build-isolation
```

`mamba-ssm` needs a matching CUDA/PyTorch stack. CPU-only installs will not run the selective scan kernels.

From this directory:

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
```

## Data (not redistributed here)

Place local copies under `data/` (ignored by git):

| Dataset | Expected files | Source |
|---|---|---|
| Wheat599 | `data/wheat599/Geno.csv`, `Pheno.csv` | CIMMYT / Crossa et al.; Wang et al. DNNGP (599 lines, 1,279 DArT markers after QC) |
| Wheat2000 | `data/wheat2000/wheat_GS_v2.RData` (`X`, `pheno`) | Ma et al. DeepGS / Crossa (2,000 lines, 33,709 DArT markers) |
| SoyBase | `data/soybase/geno-big.parquet`, `pheno_selected.parquet` | Processed matrix used in the paper: **15,878 genotyped accessions × 42,195 SNP columns**. Trait-specific n after dropping missing phenotypes: 14,485 (Yield) – 15,878 (oil, protein). Gao et al. reported 13,784 × 32,032 after a different complete-case/SNP intersection; **that subset was not used**. |

Marker order is the **column order of these files**. Wheat599 columns are DArT identifiers without chromosome coordinates. Chromosome junctions in the serialized sequence are not biological adjacencies.

Wheat599 QC used in the paper: 1,447 DArT markers → drop MAF < 0.05 → **1,279** markers; missing genotypes imputed from the marginal Bernoulli distribution (Crossa et al.). No extra mean imputation was applied at training time.

## Exact main-table settings

Shared unless noted: AdamW `lr=5e-4`, `weight_decay=0.01`, `ReduceLROnPlateau` patience 10, `torch`/`numpy` seed **42**. Published table numbers were obtained from internal mixed-precision (FP16 `autocast`) runs. The public trainer **defaults to FP32**; pass `--amp` (or `"amp": true` in JSON) to request that original mixed-precision setting. We have not re-tabulated the published means under the FP32 default. Marker matrices are standardized per fold with `StandardScaler` fitted on the training partition.

| Table | `d_model` | `d_state` | `L` | residual | decoder | batch | epochs |
|---|---|---|---|---|---|---|---|
| Wheat599 (all 4 env.) | 64 | 64 | 1 | on | `wide` | 8 | 100 |
| Wheat2000 (8 traits) | 64 | 64 | 1 | on | `wide` | 8 | 100 |
| SoyBase Hgt, protein, R1, SdWgt, Yield | 64 | 64 | 1 | on | `compact` | 32 | 100 |
| SoyBase oil, R8 | 64 | 64 | **2** | on | `compact` | 32 | **20** |
| SoyBase FC, P_DENS, POD, ST | 64 | 64 | 1 | on | `compact` | 1 | 100 |

Ablation (Wheat599 Environment 1 / `trait1`) used batch size **16**. Removing residual connections at `L=1` gave mean PCC **0.6387**; the main tables kept residual-on (**0.6198**).

Classification label maps:

- FC: `W=0`, `P=1`
- P_DENS: `Ssp=0`, `N=1`
- POD: `Tn=0`, `Br=1`, `Bl=2`
- ST: `N=0`, `S=1`, `D=2`

## Export fold IDs

```bash
python scripts/export_folds.py --format csv \
  --geno data/wheat599/Geno.csv --pheno data/wheat599/Pheno.csv \
  --trait trait1 --id-col ID --out folds/wheat599_trait1.csv
```

Each row is `sample_id,fold` where `fold` is the 1-based **test** fold. Training a fold uses all other rows. The training script also writes `outputs/<run>/folds/<trait>_folds.csv` automatically.

## Train (paper protocol)

```bash
# Wheat599 Environment 1
python -m bimsgp.train --config configs/wheat599.json \
  --geno data/wheat599/Geno.csv --pheno data/wheat599/Pheno.csv \
  --trait trait1 --outdir outputs/wheat599_trait1

# Wheat2000 grain length
python -m bimsgp.train --config configs/wheat2000.json --format rdata \
  --geno data/wheat2000/wheat_GS_v2.RData --trait GL \
  --outdir outputs/wheat2000_GL

# SoyBase oil (published L=2, 20 epochs)
python -m bimsgp.train --config configs/soybase_regression.json \
  --format parquet --geno data/soybase/geno-big.parquet \
  --pheno data/soybase/pheno_selected.parquet --id-col acid \
  --trait oil --n-layers 2 --epochs 20 --decoder compact \
  --outdir outputs/soybase_oil
```

Shell wrappers: `scripts/run_wheat599.sh`, `run_wheat2000.sh`, `run_soybase.sh`, `run_soybase_cls.sh`.

Nested sensitivity check (not used in the paper tables):

```bash
python -m bimsgp.train ... --val-frac 0.1
```

## Published fold-wise metrics

`paper_results/` copies the text files behind Tables 2–5 and the paired tests (PCC per fold for BiMSGP, DeepGS, DNNGP, GBLUP, and Wheat2000 SoyDNGP). Use these for statistical re-analysis without retraining.

`paper_results/paired_tests.csv` is the paired \(t\) / Wilcoxon table included in the revision appendix.

## Layout

```
bimsgp/          model, data loaders, KFold helpers, trainer
configs/         main-table and ablation JSON
scripts/         fold export + run wrappers
paper_results/   published metrics (not weights)
folds/           exported sample_id,fold tables (generated)
```

Original experiment scripts (machine-specific paths, checkpoints, TensorBoard logs) are **not** included. This tree is the cleaned public implementation.

## Citation

```
Liu Q, Yao X, Ma J, Cheng H, Zhou H, Ding L, Huai S, Liu X.
BiMSGP: A Bidirectional Mamba-Based Model for Scalable and Accurate
Genomic Prediction in Plants. Genes (manuscript genes-4556645).
```

## 中文说明

本仓库用于审稿人要求的可复现发布：模型代码、主表超参、随机种子、fold 划分导出，以及论文逐折指标。公开数据请自行从原文下载到 `data/`。发表用 CV **不是** nested CV：每个 epoch 在 test fold 上选最佳模型；`--val-frac` 才是训练折内验证。SoyBase 主表用处理后的 15,878 × 42,195 矩阵，按性状去缺失后 n=14,485–15,878，不是 Gao 文的 13,784 × 32,032。专利已申请，但不限制本学术实现的使用与复现。
