"""Project-wide paths and constants (cross-platform via pathlib)."""
from pathlib import Path
import os
import random

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATASET_REPO_ID = "Weni/WeniEval-Benchmark-2.0.0"
DATASET_VERSION = "2.0.0"
# Pinned Hugging Face commit, so the data never changes under us
DATASET_REVISION = "fae8f4bf60e9d9f38ee7b8d9778b8c8215835da5"
HF_CACHE_DIR = DATA_DIR / "hf_cache"
RAW_PARQUET_PATH = DATA_DIR / "weni_eval_2.0.0.parquet"

SEED = 42


def set_seeds(seed: int = SEED) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


for _d in (DATA_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)
