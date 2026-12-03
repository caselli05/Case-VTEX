"""Load the WeniEval-Benchmark-2.0.0 dataset reproducibly and cache it in data/."""
from __future__ import annotations

import pandas as pd
from datasets import load_dataset

from src.config import (
    DATASET_REPO_ID,
    DATASET_REVISION,
    HF_CACHE_DIR,
    RAW_PARQUET_PATH,
)


def load_weni_eval(force_download: bool = False) -> pd.DataFrame:
    """Return the benchmark as a DataFrame.

    On the first call, downloads the pinned revision from Hugging Face into
    ``data/hf_cache`` and saves a local snapshot at ``data/weni_eval_2.0.0.parquet``.
    Later calls read the local snapshot directly (no network needed).
    """
    if RAW_PARQUET_PATH.exists() and not force_download:
        return pd.read_parquet(RAW_PARQUET_PATH)

    ds = load_dataset(
        DATASET_REPO_ID,
        revision=DATASET_REVISION,
        split="train",  # the dataset only has a single "train" split
        cache_dir=str(HF_CACHE_DIR),
    )
    # Keep the human-readable language label instead of the integer class id
    lang_names = ds.features["language"].names
    df = ds.to_pandas()
    df["language"] = df["language"].map(lambda i: lang_names[i])

    df.to_parquet(RAW_PARQUET_PATH, index=False)
    return df
