"""Outlier detection (IQR rule) and extreme examples for section 5 of the EDA."""
from __future__ import annotations

import pandas as pd


def iqr_outliers(s: pd.Series, k: float = 1.5) -> pd.Series:
    """True where ``s`` falls outside [Q1 - k*IQR, Q3 + k*IQR]."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - k * iqr) | (s > q3 + k * iqr)


def iqr_outlier_share(series: dict[str, pd.Series], by: pd.Series | None = None) -> pd.DataFrame:
    """Share (%) of values flagged by the IQR rule, plus min and max, one row per variable.

    "global (%)" applies the rule to the whole variable; "por categoria (%)" applies it
    inside each ``by`` group. Variables whose index does not match ``by`` (e.g. one value
    per document) only get the global share.
    """
    rows = {}
    for name, s in series.items():
        row = {"global (%)": iqr_outliers(s).mean() * 100}
        if by is not None and s.index.equals(by.index):
            row["por categoria (%)"] = s.groupby(by).transform(iqr_outliers).mean() * 100
        row["min"], row["max"] = s.min(), s.max()
        rows[name] = row
    return pd.DataFrame(rows).T.round(1)


def _ends(df: pd.DataFrame, column: str, n: int) -> pd.DataFrame:
    """The ``n`` smallest and ``n`` largest rows of ``column``, labelled "menor k" / "maior k"."""
    low = df.nsmallest(n, column).assign(extremo=[f"menor {i}" for i in range(1, n + 1)])
    high = df.nlargest(n, column).assign(extremo=[f"maior {i}" for i in range(1, n + 1)])
    return pd.concat([low, high])


def extremes_table(df: pd.DataFrame, column: str, text: pd.Series, n: int = 5,
                   language: str = "pt-br") -> pd.DataFrame:
    """The ``n`` smallest and largest rows of ``column`` in one language, with their ``text``."""
    sub = df[df["language"] == language].assign(texto=text)
    return _ends(sub, column, n)[["extremo", "id", "data_category", column, "texto"]].reset_index(drop=True)


def top1_all_languages(df: pd.DataFrame, column: str, text: pd.Series,
                       language: str = "pt-br") -> pd.DataFrame:
    """The smallest and largest row of ``column`` in ``language``, shown in every language of its id."""
    ends = _ends(df[df["language"] == language], column, 1).set_index("id")["extremo"]
    rows = df[df["id"].isin(ends.index)].assign(texto=text, extremo=lambda d: d["id"].map(ends))
    return (rows.sort_values(["extremo", "language"], ascending=[False, True])
            [["extremo", "id", "language", "data_category", column, "texto"]].reset_index(drop=True))


def ratio_extremes(df: pd.DataFrame, ratio: pd.DataFrame, text: str = "question",
                   n: int = 3, base: str = "pt-br") -> pd.DataFrame:
    """The ``n`` smallest and largest translation ratios (output of ``length_ratio``),
    with the ``base`` text next to the translated one."""
    long = ratio.stack().rename("ratio").reset_index()  # columns: id, language, ratio
    texts = df.set_index(["id", "language"])[text]
    ends = _ends(long, "ratio", n)
    ends[f"{text} ({base})"] = [texts.get((i, base)) for i in ends["id"]]
    ends[f"{text} (tradução)"] = [texts.get((i, lang)) for i, lang in zip(ends["id"], ends["language"])]
    return ends[["extremo", "id", "language", "ratio", f"{text} ({base})", f"{text} (tradução)"]].round(
        {"ratio": 2}).reset_index(drop=True)
