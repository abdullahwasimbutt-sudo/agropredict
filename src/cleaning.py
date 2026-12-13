"""Load and clean the Crop Recommendation data.

Everything here is row-level and learns nothing from the data (no means, no
scalers), so it is safe to run before the train/test split. Anything learned
lives inside the scikit-learn Pipeline (src/pipeline.py).
"""
from __future__ import annotations

import pandas as pd

from src.config import FEATURES, PHYSICAL, RAW_CSV, RENAME_MAP, TARGET


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    df = df.rename(columns=RENAME_MAP)
    missing_cols = set(RENAME_MAP.values()) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Unexpected CSV header, missing: {missing_cols}")

    n0 = len(df)
    n_missing = int(df[FEATURES + [TARGET]].isna().any(axis=1).sum())
    df = df.dropna(subset=FEATURES + [TARGET])

    # Exact duplicate rows would let the same example sit in both train and
    # test, which inflates the test score. The published file has none, but
    # the check stays so a different copy of the data can't sneak them in.
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates()

    # Physically impossible values (e.g. humidity above 100 %, pH above 14).
    bad = pd.Series(False, index=df.index)
    for col, (lo, hi) in PHYSICAL.items():
        if lo is not None:
            bad |= df[col] < lo
        if hi is not None:
            bad |= df[col] > hi
    n_bad = int(bad.sum())
    df = df[~bad]

    df[TARGET] = df[TARGET].str.strip().str.lower()
    df = df.reset_index(drop=True)
    if verbose:
        print(f"Rows: {n0} raw -> {len(df)} clean | missing dropped {n_missing}, "
              f"duplicates dropped {n_dup}, impossible values dropped {n_bad}")
        print(f"Crops: {df[TARGET].nunique()} | rows per crop: "
              f"min {df[TARGET].value_counts().min()}, max {df[TARGET].value_counts().max()}")
    return df[FEATURES + [TARGET]]


def load_clean(verbose: bool = False) -> pd.DataFrame:
    return clean(load_raw(), verbose=verbose)


if __name__ == "__main__":
    print(load_clean(verbose=True).describe().T.round(2))
