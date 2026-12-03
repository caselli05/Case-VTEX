"""Detect missing values, including ones disguised as text or empty objects."""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd

# Strings that mean "no value" once stripped and lowercased.
MISSING_TOKENS = {"nan", "none", "null", "n/a", "na"}


def missing_kind(value) -> str | None:
    """Return which kind of missing value ``value`` is, or ``None`` if it is filled."""
    if isinstance(value, dict):
        # A dict whose values are all missing, e.g. {'kind': None} or {} (all() of empty is True).
        return "dict nulo" if all(missing_kind(v) for v in value.values()) else None
    if isinstance(value, (list, tuple, np.ndarray)):
        return "lista vazia" if len(value) == 0 else None
    if isinstance(value, str):
        text = value.strip()
        if text == "":
            return "string vazia"
        if text.lower() in MISSING_TOKENS:
            return "string 'nan'/'None'"
        if text.startswith("{") and text.endswith("}"):
            # Dicts saved as text, e.g. "{'kind': 'None'}".
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return None
            return missing_kind(parsed) if isinstance(parsed, dict) else None
        return None
    if pd.isna(value):
        return "NaN/None real"
    return None


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Count missing values per column, split by kind, with the total and % of rows."""
    kinds = df.apply(lambda col: col.map(missing_kind))
    report = kinds.apply(lambda col: col.value_counts()).T.fillna(0).astype(int)
    report["total"] = report.sum(axis=1)
    report["pct_total"] = (report["total"] / len(df) * 100).round(1)
    return report.sort_values("total", ascending=False)
