"""Numeric variables derived from the text and list columns."""
from __future__ import annotations

import pandas as pd


def add_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with one numeric column per row-level measure.

    n_chunks: chunks in ``chunks_big``; content_chars: characters in ``content``;
    n_classes: items in ``classes``; n_instructions: items in ``instructions``.
    """
    out = df.copy()
    out["n_chunks"] = df["chunks_big"].map(len)
    out["content_chars"] = df["content"].str.len()
    out["n_classes"] = df["classes"].map(len)
    out["n_instructions"] = df["instructions"].map(len)
    return out


def questions_per_content(df: pd.DataFrame) -> pd.Series:
    """Distinct scenarios (ids) that use each ``content``, one value per document.

    Each id is the same question in up to 3 languages, so ids are counted, not rows.
    """
    return df.groupby("content")["id"].nunique().rename("questions_per_content")


def numeric_summary(series: dict[str, pd.Series]) -> pd.DataFrame:
    """describe() plus skewness and kurtosis, one row per variable."""
    summary = pd.DataFrame({name: s.describe() for name, s in series.items()}).T
    summary["skew"] = [s.skew() for s in series.values()]
    summary["kurtosis"] = [s.kurt() for s in series.values()]
    return summary.round(2)
