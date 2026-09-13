"""Shared 10-fold assignments (sklearn KFold / StratifiedKFold, seed 42)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

SEED = 42
N_SPLITS = 10


def make_kfold(n_samples: int, seed: int = SEED, n_splits: int = N_SPLITS) -> KFold:
    return KFold(n_splits=n_splits, shuffle=True, random_state=seed)


def make_stratified_kfold(seed: int = SEED, n_splits: int = N_SPLITS) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def assignments_from_kfold(ids, y=None, stratified: bool = False, seed: int = SEED) -> pd.DataFrame:
    """Return a table with columns sample_id, fold (1-based test-fold index)."""
    ids = np.asarray(ids)
    n = len(ids)
    fold = np.zeros(n, dtype=int)
    if stratified:
        splitter = make_stratified_kfold(seed=seed)
        splits = splitter.split(np.zeros(n), y)
    else:
        splitter = make_kfold(n, seed=seed)
        splits = splitter.split(np.zeros(n))
    for i, (_, test_index) in enumerate(splits, start=1):
        fold[test_index] = i
    return pd.DataFrame({"sample_id": ids.astype(str), "fold": fold})


def save_assignments(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_assignments(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)
