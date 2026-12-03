"""Text-length measures and cross-language comparisons for section 4 of the EDA."""
from __future__ import annotations

import pandas as pd

from src.eda.chunks import chunk_text

LANGUAGE_PAIRS = [("pt-br", "en-us"), ("pt-br", "es-es"), ("en-us", "es-es")]


def add_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with length measures of the user message and the chunk.

    question_chars / question_words / question_newlines: size of ``question``;
    chunk_chars: characters in the single chunk of ``chunks_big``.
    """
    out = df.copy()
    out["question_chars"] = df["question"].str.len()
    out["question_words"] = df["question"].str.split().str.len()
    out["question_newlines"] = df["question"].str.count("\n")
    out["chunk_chars"] = chunk_text(df).str.len()
    return out


def _by_id(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """One row per id, one column per language, holding ``column``'s value."""
    return df.groupby(["id", "language"])[column].first().unstack()


def length_ratio(df: pd.DataFrame, column: str, base: str = "pt-br") -> pd.DataFrame:
    """Per id: ``column`` in each other language divided by its value in ``base``."""
    wide = _by_id(df, column)
    return wide.drop(columns=base).div(wide[base], axis=0)


def language_agreement(df: pd.DataFrame, columns: list[str], by: str = "data_category") -> pd.DataFrame:
    """Share of ids whose value is identical between each pair of languages, per ``by`` group.

    Only ids present in both languages of a pair are counted.
    """
    group = df.groupby("id")[by].first()
    rows = {}
    for col in columns:
        wide = _by_id(df, col)
        for a, b in LANGUAGE_PAIRS:
            both = wide[[a, b]].dropna()
            rows[f"{col}: {a} = {b}"] = (both[a] == both[b]).groupby(group).mean()
    return pd.DataFrame(rows).T
