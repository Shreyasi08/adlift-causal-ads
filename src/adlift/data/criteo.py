"""Criteo Uplift Prediction Dataset: download once, cache as compact parquet, sample.

Source: Diemert, Betlei, Renaudin, Amini (2018), "A Large Scale Benchmark for Uplift
Modeling", AdKDD @ KDD 2018 (v2.1, ~13.98M rows). Distributed by Criteo AI Lab under
CC BY-NC-SA 4.0. Loaded with ``sklift.datasets.fetch_criteo``; its download URL (Criteo S3
bucket) returned 404 when this was built, so we fall back to Criteo's official Hugging Face
copy of the same v2.1 file (``criteo/criteo-uplift``).

Columns: f0..f11 (anonymized, float), treatment (randomized assignment, ~85% treated),
exposure (whether an ad was actually shown), visit, conversion (binary outcomes).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from adlift.data.io import RAW_DIR

CRITEO_DIR = RAW_DIR / "criteo"
CRITEO_PARQUET = CRITEO_DIR / "criteo_uplift_v21.parquet"
HF_URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
    "criteo-research-uplift-v2.1.csv.gz"
)
EXPECTED_ROWS = 13_979_592
FEATURES = [f"f{i}" for i in range(12)]
FLAGS = ["treatment", "exposure", "visit", "conversion"]


def _fetch_raw() -> tuple[pd.DataFrame, str]:
    """Raw dataframe and the source it came from (sklift first, official HF copy second)."""
    try:
        from sklift.datasets import fetch_criteo

        data, target, treatment = fetch_criteo(
            target_col="all", treatment_col="all", data_home=str(CRITEO_DIR), return_X_y_t=True
        )
        return pd.concat([data, target, treatment], axis=1), "sklift.datasets.fetch_criteo"
    except Exception as err:  # noqa: BLE001 - any download failure triggers the fallback
        print(f"  sklift fetch_criteo failed ({type(err).__name__}: {err}); using {HF_URL}")
    import urllib.request

    gz = CRITEO_DIR / "criteo-research-uplift-v2.1.csv.gz"
    if not gz.exists():
        urllib.request.urlretrieve(HF_URL, gz)
    return pd.read_csv(gz), HF_URL


def load_criteo() -> pd.DataFrame:
    """Full dataset with float32 features and int8 flags (downloads + caches on first call)."""
    if CRITEO_PARQUET.exists():
        return pd.read_parquet(CRITEO_PARQUET)
    CRITEO_DIR.mkdir(parents=True, exist_ok=True)
    df, source = _fetch_raw()
    df[FEATURES] = df[FEATURES].astype(np.float32)
    df[FLAGS] = df[FLAGS].astype(np.int8)
    df = df[FEATURES + FLAGS].reset_index(drop=True)
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Criteo: expected {EXPECTED_ROWS:,} rows, got {len(df):,}")
    df.to_parquet(CRITEO_PARQUET, index=False)
    (CRITEO_DIR / "SOURCE.txt").write_text(source + "\n")
    return df


def criteo_source() -> str:
    """Where the cached copy was downloaded from."""
    f = CRITEO_DIR / "SOURCE.txt"
    return f.read_text().strip() if f.exists() else "unknown"


def stratified_sample(
    df: pd.DataFrame,
    fraction: float,
    seed: int,
    by: tuple[str, ...] = ("treatment", "visit", "conversion"),
) -> pd.DataFrame:
    """Proportional stratified random sample (keeps treatment share and rare-outcome rates)."""
    rng = np.random.default_rng(seed)
    keys = np.zeros(len(df), dtype=np.int64)
    for c in by:
        keys = keys * 2 + df[c].to_numpy().astype(np.int64)
    picked = []
    for k in np.unique(keys):
        idx = np.flatnonzero(keys == k)
        m = int(round(fraction * len(idx)))
        picked.append(rng.choice(idx, size=m, replace=False))
    return df.iloc[np.sort(np.concatenate(picked))].reset_index(drop=True)
