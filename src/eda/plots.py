"""Plotting helpers for the EDA notebook."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src.eda.missing import missing_kind

BAR_COLOR = "#257de0"
TEXT_COLOR = "#666666"
GRID_COLOR = "#e7e7e7"
MISSING_LABEL = "(ausente)"


def plot_category_counts(df: pd.DataFrame, columns: list[str]) -> plt.Figure:
    """Horizontal bar chart of value counts, one row per column, most frequent on top.

    Raw values are kept as they are (no spelling normalization), so inconsistent
    labels show up as separate bars. All missing kinds are grouped as "(ausente)".
    """
    counts = {}
    for col in columns:
        values = df[col].where(df[col].map(missing_kind).isna(), MISSING_LABEL)
        counts[col] = values.value_counts().sort_values()

    heights = [len(c) + 2 for c in counts.values()]
    fig, axes = plt.subplots(
        len(columns), 1, figsize=(10, sum(heights) * 0.28),
        gridspec_kw={"height_ratios": heights}, layout="constrained",
    )
    for ax, (col, c) in zip(axes, counts.items()):
        ax.barh(c.index, c.values, color=BAR_COLOR, height=0.7)
        ax.bar_label(ax.containers[0], padding=3, fontsize=8, color=TEXT_COLOR)
        ax.set_title(f"{col} ({len(c)} valores distintos)", loc="left", fontsize=11)
        ax.set_xlabel("nº de linhas", color=TEXT_COLOR, fontsize=9)
        ax.tick_params(colors=TEXT_COLOR, labelsize=9)
        ax.grid(axis="x", color=GRID_COLOR)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, c.max() * 1.12)
    fig.suptitle("Frequência das variáveis categóricas", fontsize=14, x=0.01, ha="left")
    return fig


def plot_crosstab(ct: pd.DataFrame, title: str, ax: plt.Axes | None = None,
                  fmt: str = "d") -> plt.Axes:
    """Heatmap of a crosstab, one sequential hue, with the value in each cell.

    ``fmt`` formats the cell values: "d" for counts, ".1%" for proportions.
    """
    import seaborn as sns

    if ax is None:
        _, ax = plt.subplots(figsize=(1.6 * ct.shape[1] + 3, 0.45 * ct.shape[0] + 1.5))
    # vmin=0: color starts at zero, so tiny differences between similar cells are not exaggerated.
    sns.heatmap(ct, annot=True, fmt=fmt, cmap="Blues", vmin=0, cbar=False, linewidths=2,
                linecolor="white", annot_kws={"fontsize": 9}, ax=ax)
    ax.set_title(title, loc="left", fontsize=11)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9, length=0)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    ax.tick_params(axis="y", rotation=0)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    return ax


def plot_hist_box(variables: dict[str, pd.Series], by: pd.Series | None = None) -> plt.Figure:
    """One row per variable: histogram on the left, boxplot on the right.

    Variables that share ``by``'s index (row-level) get one box per group of ``by``;
    the others (e.g. one value per document) get a single box.
    """
    fig, axes = plt.subplots(len(variables), 2, figsize=(13, 3.2 * len(variables)),
                             width_ratios=[1, 1.2], layout="constrained", squeeze=False)
    for (ax_hist, ax_box), (name, s) in zip(axes, variables.items()):
        s = s.dropna()
        ax_hist.hist(s, bins=40, color=BAR_COLOR, edgecolor="white", linewidth=0.5)
        ax_hist.axvline(s.mean(), color="#333333", linestyle="--", linewidth=1, label=f"média {s.mean():.1f}")
        ax_hist.axvline(s.median(), color="#333333", linestyle=":", linewidth=1.5, label=f"mediana {s.median():.1f}")
        ax_hist.legend(fontsize=8, frameon=False)
        ax_hist.set_title(f"{name}: histograma", loc="left", fontsize=11)
        ax_hist.set_ylabel("frequência", color=TEXT_COLOR, fontsize=9)

        if by is not None and s.index.isin(by.index).all():
            groups = by.loc[s.index]
            labels = sorted(groups.unique())
            data = [s[groups == g] for g in labels]
        else:
            labels, data = ["todos"], [s]
        ax_box.boxplot(data, vert=False, tick_labels=labels, widths=0.6, patch_artist=True,
                       boxprops={"facecolor": "#cfe2f8", "edgecolor": BAR_COLOR},
                       medianprops={"color": BAR_COLOR, "linewidth": 2},
                       flierprops={"marker": "o", "markersize": 3, "markerfacecolor": TEXT_COLOR,
                                   "markeredgecolor": "none", "alpha": 0.5})
        ax_box.set_title(f"{name}: boxplot", loc="left", fontsize=11)

        for ax in (ax_hist, ax_box):
            ax.set_xlabel(name, color=TEXT_COLOR, fontsize=9)
            ax.tick_params(colors=TEXT_COLOR, labelsize=9)
            ax.grid(axis="x", color=GRID_COLOR)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_observed_vs_expected(table: pd.DataFrame, title: str, xlabel: str) -> plt.Axes:
    """Grouped horizontal bars: first column (observed) in the main color, second (reference) in gray."""
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(table) + 1.4), layout="constrained")
    y = range(len(table))
    height = 0.38
    obs, ref = table.columns[:2]
    bars_obs = ax.barh([i - height / 2 for i in y], table[obs], height, color=BAR_COLOR, label=obs)
    bars_ref = ax.barh([i + height / 2 for i in y], table[ref], height, color="#b5b5b5", label=ref)
    for bars in (bars_obs, bars_ref):
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8, color=TEXT_COLOR)
    ax.set_yticks(list(y), table.index)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel, color=TEXT_COLOR, fontsize=9)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    ax.grid(axis="x", color=GRID_COLOR)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, table[[obs, ref]].to_numpy().max() * 1.15)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    return ax
