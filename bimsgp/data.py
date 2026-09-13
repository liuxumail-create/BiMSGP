"""Load genotype/phenotype tables used in the paper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suf = path.suffix.lower()
    if suf == ".csv":
        return pd.read_csv(path)
    if suf in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suf == ".rdata":
        import pyreadr

        obj = pyreadr.read_r(str(path))
        if "X" in obj and "pheno" in obj:
            return obj  # type: ignore[return-value]
        raise ValueError(f"RData file must contain X and pheno: {path}")
    raise ValueError(f"Unsupported table format: {path}")


def load_csv_pair(
    geno_path: str | Path,
    pheno_path: str | Path,
    trait: str,
    id_col: str = "ID",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, y, sample_ids) after inner-joining on id_col and dropping NA."""
    geno = pd.read_csv(geno_path)
    pheno = pd.read_csv(pheno_path)
    if id_col not in geno.columns:
        geno = geno.rename(columns={geno.columns[0]: id_col})
    pheno = pheno[[id_col, trait]].drop_duplicates(subset=id_col, keep="first")
    pheno[trait] = pd.to_numeric(pheno[trait], errors="coerce")
    pheno = pheno.dropna(subset=[trait])
    merged = pd.merge(geno, pheno, on=id_col, how="inner").dropna()
    ids = merged[id_col].astype(str).to_numpy()
    y = merged[[trait]].to_numpy(dtype=np.float32)
    X = merged.drop(columns=[id_col, trait]).to_numpy(dtype=np.float32)
    return X, y, ids


def load_joined_table(
    geno_path: str | Path,
    pheno_path: str | Path,
    trait: str,
    id_col: str,
    numeric_y: bool = True,
    keep_labels=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    geno_path, pheno_path = Path(geno_path), Path(pheno_path)
    geno = pd.read_parquet(geno_path) if geno_path.suffix.lower() in {".parquet", ".pq"} else pd.read_csv(geno_path)
    pheno = pd.read_parquet(pheno_path) if pheno_path.suffix.lower() in {".parquet", ".pq"} else pd.read_csv(pheno_path)
    if id_col not in geno.columns:
        geno = geno.rename(columns={geno.columns[0]: id_col})
    pheno = pheno[[id_col, trait]].drop_duplicates(subset=id_col, keep="first")
    pheno = pheno.dropna(subset=[trait])
    if keep_labels is not None:
        pheno = pheno[pheno[trait].isin(list(keep_labels))]
    if numeric_y:
        pheno[trait] = pd.to_numeric(pheno[trait], errors="coerce")
        pheno = pheno.dropna(subset=[trait])
    merged = pd.merge(geno, pheno, on=id_col, how="inner").dropna()
    ids = merged[id_col].astype(str).to_numpy()
    if numeric_y:
        y = merged[[trait]].to_numpy(dtype=np.float32)
    else:
        y = merged[trait].to_numpy()
    X = merged.drop(columns=[id_col, trait]).to_numpy(dtype=np.float32)
    return X, y, ids


def load_soybase_parquet(
    geno_path: str | Path,
    pheno_path: str | Path,
    trait: str,
    id_col: str = "acid",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return load_joined_table(geno_path, pheno_path, trait, id_col, numeric_y=True)


def load_wheat2000_rdata(
    rdata_path: str | Path,
    trait: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pyreadr

    obj = pyreadr.read_r(str(rdata_path))
    X = obj["X"].to_numpy(dtype=np.float32)
    pheno = obj["pheno"]
    if trait not in pheno.columns:
        raise ValueError(f"Trait {trait!r} not in {list(pheno.columns)}")
    y = pheno[[trait]].to_numpy(dtype=np.float32)
    if "Unnamed: 0" in obj["X"].columns or obj["X"].index is not None:
        ids = np.array([str(i) for i in obj["X"].index], dtype=object)
    else:
        ids = np.array([str(i) for i in range(len(X))], dtype=object)
    mask = ~np.isnan(y.reshape(-1))
    return X[mask], y[mask], ids[mask]


def encode_labels(values, label_map: dict) -> np.ndarray:
    series = pd.Series(values)
    mapped = series.map(label_map)
    if mapped.isna().any():
        bad = series[mapped.isna()].unique().tolist()
        raise ValueError(f"Unmapped labels: {bad}")
    return mapped.to_numpy(dtype=np.int64)
