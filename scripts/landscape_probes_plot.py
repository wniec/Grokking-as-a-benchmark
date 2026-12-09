"""The landscape-probe figure: minima generalization, spread, and plateaus by suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from figstyle import GRID, TXT, TXT2


def plot_landscape(df: pd.DataFrame, out: Path):
    """Minima generalization (range per problem) + spread + plateau, by suite."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SC = {"gaab": "#257de0", "mnist": "#00b894", "cornn": "#6a4ce2", "bbob": "#f2a600"}
    suites = [s for s in ("gaab", "mnist", "cornn", "bbob") if s in set(df.suite)]
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": TXT2})
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.5, 1, 1]})

    order = pd.concat([df[df.suite == s].sort_values("mean_test_acc") for s in suites]).reset_index(
        drop=True
    )
    x = np.arange(len(order))
    for xi, (_, r) in zip(x, order.iterrows()):
        c = SC.get(r.suite, TXT2)
        ax[0].plot([xi, xi], [r.min_test_acc, r.max_test_acc], color=c, lw=2, alpha=0.55, zorder=2)
        ax[0].scatter(
            xi, r.mean_test_acc, color=c, s=24, zorder=3, edgecolors="white", linewidths=0.5
        )
    pos = 0
    for s in suites:
        n = (order.suite == s).sum()
        ax[0].text(
            pos + n / 2,
            1.03,
            s.upper(),
            ha="center",
            color=SC.get(s, TXT),
            fontweight="bold",
            fontsize=9,
        )
        pos += n
        if pos < len(order):
            ax[0].axvline(pos - 0.5, color=TXT2, ls=":", lw=1)
    ax[0].set_ylabel("test accuracy / R^2 at local minima", color=TXT)
    ax[0].set_xlabel("problem (sorted by mean, within suite)", color=TXT)
    ax[0].set_title(
        "Generalization of local minima: min-mean-max per problem",
        fontweight="bold",
        color=TXT,
        loc="left",
        fontsize=11,
    )
    ax[0].set_ylim(0, 1.08)
    ax[0].set_xticks([])
    for sp in ("top", "right"):
        ax[0].spines[sp].set_visible(False)
    ax[0].grid(True, axis="y", color=GRID, lw=0.8, zorder=0)
    ax[0].set_axisbelow(True)

    def violin(a, col, title, ylab):
        data = [df[df.suite == s][col].values for s in suites]
        parts = a.violinplot(data, showmedians=True, showextrema=False)
        for pc, s in zip(parts["bodies"], suites):
            pc.set_facecolor(SC.get(s, TXT2))
            pc.set_alpha(0.55)
        parts["cmedians"].set_color(TXT)
        for i, s in enumerate(suites, 1):
            arr = df[df.suite == s][col].values
            a.scatter(
                np.random.default_rng(i).normal(i, 0.04, len(arr)),
                arr,
                s=12,
                color=TXT2,
                alpha=0.5,
                zorder=4,
                edgecolors="none",
            )
        a.set_xticks(range(1, len(suites) + 1))
        a.set_xticklabels([s.upper() for s in suites])
        a.set_ylabel(ylab, color=TXT)
        a.set_title(title, fontweight="bold", color=TXT, loc="left", fontsize=11)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(True, axis="y", color=GRID, lw=0.8, zorder=0)
        a.set_axisbelow(True)

    violin(
        ax[1],
        "std_test_acc",
        "Spread of minima generalization\n(within a problem)",
        "std across minima",
    )
    violin(
        ax[2],
        "plateau_frac",
        "Optimization time on a plateau",
        "fraction of Adam steps on a plateau",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)
