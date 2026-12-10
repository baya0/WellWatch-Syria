"""The figures used in the reports, with one consistent look.

Classes always keep the same colour: irrigated blue, rainfed orange, fallow grey.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .evaluation import Evaluation
from .labels import CLASSES
from .seasons import MONTHS

INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, SURFACE = "#e1e0d9", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
CLASS_COLOURS = {
    "winter": {2: BLUE, 1: ORANGE, 0: MUTED},
    "summer": {1: BLUE, 0: MUTED},
}
BLUES = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": "#c3c2b7",
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 2,
            "legend.frameon": False,
            "font.size": 9.5,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def rainfall(table: pd.DataFrame, drought_below: float, highlight=(2019, 2021, 2025)) -> plt.Figure:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    style()
    fig, ax = plt.subplots(figsize=(10, 3.6), layout="constrained")
    colours = [ORANGE if d else BLUE for d in table["drought"]]
    ax.bar(table["season_end"], table["pct_of_normal"], color=colours, width=0.7)
    ax.axhline(100, color=MUTED, linewidth=1)
    ax.axhline(drought_below, color=MUTED, linewidth=1, linestyle="--")
    for year in highlight:
        row = table[table["season_end"] == year]
        if len(row):
            top = max(float(row["pct_of_normal"].iloc[0]), drought_below)
            ax.annotate(
                f"{year - 1}/{str(year)[2:]}",
                (year, top),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=INK,
            )
    ax.set_ylabel("October-May rain, % of normal")
    ax.set_title("Rain by season over the study area (CHIRPS v3)")
    ax.grid(axis="x", visible=False)
    ax.legend(
        handles=[
            Patch(color=BLUE, label="normal or wet season"),
            Patch(color=ORANGE, label=f"drought (below {drought_below:.0f}% of normal)"),
            Line2D([], [], color=MUTED, linewidth=1, label="normal (100%)"),
            Line2D([], [], color=MUTED, linewidth=1, linestyle="--", label="drought threshold"),
        ],
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        fontsize=8,
    )
    return fig


def class_balance(table: pd.DataFrame, season: str = "winter") -> plt.Figure:
    style()
    names = CLASSES[season]
    counts = pd.crosstab(table["year"], table[f"{season}_class"]).reindex(columns=list(names), fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained")
    x = np.arange(len(counts))
    width = 0.8 / len(names)
    for i, cls in enumerate(names):
        ax.bar(x + i * width, counts[cls], width * 0.92, color=CLASS_COLOURS[season][cls], label=names[cls])
    ax.set_xticks(x + width * (len(names) - 1) / 2, counts.index.astype(str))
    ax.set_ylabel("labeled sites")
    ax.set_title(f"{season.capitalize()} labels per year")
    ax.legend(ncols=len(names), loc="upper left", bbox_to_anchor=(0, -0.12))
    ax.grid(axis="x", visible=False)
    return fig


def ndvi_curves(table: pd.DataFrame, season: str = "winter") -> plt.Figure:
    """Mean NDVI through the agricultural year for each class, one panel per year."""
    style()
    columns = [f"ndvi_{m}" for m in MONTHS]
    years = sorted(table["year"].unique())
    fig, axes = plt.subplots(1, len(years), figsize=(4.2 * len(years), 3.5), sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    x = np.arange(len(MONTHS))
    for ax, year in zip(axes, years, strict=True):
        rows = table[table["year"] == year]
        for cls, name in CLASSES[season].items():
            values = rows.loc[rows[f"{season}_class"] == cls, columns]
            if values.empty:
                continue
            mean, sd = values.mean().to_numpy(), values.std().to_numpy()
            colour = CLASS_COLOURS[season][cls]
            ax.fill_between(x, mean - sd, mean + sd, color=colour, alpha=0.12, linewidth=0)
            ax.plot(x, mean, color=colour, label=f"{name} (n={len(values)})")
        ax.set_xticks(x, [m.capitalize() for m in MONTHS], fontsize=7.5)
        ax.set_title(f"{year - 1}/{str(year)[2:]}")
        ax.legend(fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("NDVI")
    fig.suptitle("Greenness through the year, by label", color=INK, fontweight="bold")
    return fig


def confusion(evaluation: Evaluation, season: str = "winter") -> plt.Figure:
    style()
    names = [CLASSES[season][c] for c in evaluation.classes]
    m = pd.crosstab(
        pd.Categorical(evaluation.y_true, evaluation.classes),
        pd.Categorical(evaluation.y_pred, evaluation.classes),
        dropna=False,
    ).to_numpy()
    share = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(share, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUES), vmin=0, vmax=1)
    for (i, j), value in np.ndenumerate(share):
        ax.text(
            j,
            i,
            f"{value:.0%}\n({m[i, j]})",
            ha="center",
            va="center",
            fontsize=8.5,
            color="#ffffff" if value > 0.55 else INK,
        )
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("labeled")
    ax.grid(False)
    ax.set_title(f"{evaluation.model}, {evaluation.scheme}\nmacro-F1 {evaluation.macro_f1:.2f}")
    return fig


def roc(evaluation: Evaluation, season: str = "winter") -> plt.Figure:
    from sklearn.metrics import roc_auc_score, roc_curve

    style()
    if evaluation.proba is None:
        raise ValueError(f"{evaluation.model} gives no probabilities")
    fig, ax = plt.subplots(figsize=(4.4, 4))
    for k, cls in enumerate(evaluation.classes):
        truth = (evaluation.y_true == cls).astype(int)
        if truth.min() == truth.max():
            continue
        fpr, tpr, _ = roc_curve(truth, evaluation.proba[:, k])
        auc = roc_auc_score(truth, evaluation.proba[:, k])
        ax.plot(fpr, tpr, color=CLASS_COLOURS[season][cls], label=f"{CLASSES[season][cls]} (AUC {auc:.2f})")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(f"{evaluation.model}: one class against the rest")
    ax.legend(loc="lower right")
    return fig


def reliability(table: pd.DataFrame, title: str = "Is the confidence honest?") -> plt.Figure:
    """Confidence against the share that is right, from ``evaluation.calibration``."""
    style()
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="perfectly calibrated")
    ax.plot(table["confidence"], table["accuracy"], color=BLUE, marker="o", markersize=5, label="Random Forest")
    for conf, acc, n in zip(table["confidence"], table["accuracy"], table["n"], strict=True):
        ax.annotate(f"{n}", (conf, acc), textcoords="offset points", xytext=(4, -10), fontsize=7.5, color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("confidence (share of trees that agree)")
    ax.set_ylabel("share of places predicted correctly")
    ax.set_title(f"{title}\nexpected calibration error {table.attrs.get('ece', float('nan')):.3f}")
    ax.legend(loc="upper left")
    return fig


def areas_by_year(table: pd.DataFrame) -> plt.Figure:
    """Rain-fed and irrigated cropland area per year next to the rain, from ``yearcheck.areas_vs_rain``."""
    style()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 4.8), sharex=True, layout="constrained")
    years = table["year"].astype(int).to_numpy()
    # Orange and blue stay with the crop classes, so rain is drawn in greys.
    colours = [INK_2 if d else "#c3c2b7" for d in table["drought"]]
    top.bar(years, table["pct_of_normal"], color=colours, width=0.6)
    top.axhline(100, color=MUTED, linewidth=1)
    for year, pct, dry in zip(years, table["pct_of_normal"], table["drought"], strict=True):
        if dry:
            top.annotate("drought", (year, pct), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    top.set_ylabel("rain, % of normal")
    top.set_title("Areas should follow the rain: rain-fed falls in droughts, irrigated holds")
    top.grid(axis="x", visible=False)
    bottom.plot(years, table["rainfed_km2"], color=ORANGE, marker="o", label="rain-fed (winter)")
    bottom.plot(years, table["irrigated_km2"], color=BLUE, marker="o", label="irrigated (winter)")
    bottom.set_ylabel("cropland area, km²")
    bottom.set_xticks(years, [str(y) for y in years])
    bottom.set_ylim(0, 1.3 * table[["rainfed_km2", "irrigated_km2"]].to_numpy().max())
    bottom.legend(loc="upper left", ncols=2)
    return fig


def year_coverage(report: pd.DataFrame) -> plt.Figure:
    """Share of each year's site-years inside the label years' area of applicability."""
    style()
    fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
    years = report["year"].astype(int).to_numpy()
    colours = [
        BLUE if labeled else (MUTED if inside >= 0.9 else ORANGE)
        for labeled, inside in zip(report["labeled"], report["inside"], strict=True)
    ]
    ax.bar(years, 100 * report["inside"], color=colours, width=0.6)
    ax.axhline(90, color=INK_2, linewidth=1, linestyle="--")
    ax.annotate("covered", (years.max() + 0.45, 90), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=8)
    ax.set_xticks(years, [str(y) for y in years])
    ax.set_ylim(0, 105)
    ax.set_ylabel("site-years inside, %")
    ax.set_title("Do the label years (blue) cover the conditions of every year?")
    ax.grid(axis="x", visible=False)
    return fig


def importance(values: pd.Series, top: int = 15, title: str = "What the model relies on") -> plt.Figure:
    style()
    values = values.sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(5.5, 0.28 * len(values) + 1))
    ax.barh(values.index, values.to_numpy(), color=BLUE, height=0.6)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return fig
