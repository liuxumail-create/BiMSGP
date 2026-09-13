# Fold assignments

Each CSV has columns `sample_id,fold`. `fold` is the 1-based **test** fold from
`KFold` or `StratifiedKFold` (`n_splits=10`, `shuffle=True`, `random_state=42`).

- `wheat599_trait*.csv`: genotype IDs from `Geno.csv` (n=599). All four environments share the same individuals, so the four files are identical.
- `wheat2000_rowindex.csv`: row index `0..1999` of matrix `X` in `wheat_GS_v2.RData` (no missing phenotypes in the published traits).
- `soybase_*.csv`: accession IDs (`acid`) after dropping missing labels for that trait. Classification files used `StratifiedKFold`.

Regenerate with `python scripts/export_folds.py`.
