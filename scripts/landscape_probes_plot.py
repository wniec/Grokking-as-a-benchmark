"""The landscape-probe figure: minima generalization, spread, and plateaus by suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from figstyle import SUITE_COLORS, SUITE_ORDER, TXT, TXT2, despine, family, is_control


def _suite_order(df: pd.DataFrame) -> list[str]:
    """Main suites in their fixed order, then the controls."""
    present = set(df.suite)
    return [s for s in SUITE_ORDER if s in present] + sorted(present - set(SUITE_ORDER))


def plot_landscape(df: pd.DataFrame, out: Path):
    """Minima generalization (range per problem) + spread + plateau, by suite."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    suites = _suite_order(df)
    color = {s: SUITE_COLORS.get(family(s), TXT2) for s in suites}
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": TXT2})
    fig = plt.figure(figsize=(max(14, 1.1 * len(suites) + 6), 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    ax0, ax1, ax2 = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    # A. min-mean-max generalization of the minima, one column per problem.
    order = pd.concat([df[df.suite == s].sort_values("mean_gen") for s in suites])
    order = order.reset_index(drop=True)
    for xi, r in order.iterrows():
        c = color[r.suite]
        ax0.plot([xi, xi], [r.min_gen, r.max_gen], color=c, lw=2, alpha=0.55, zorder=2)
        ax0.scatter(xi, r.mean_gen, color=c, s=24, zorder=3, edgecolors="white", linewidths=0.5)
    pos = 0
    for s in suites:
        n = int((order.suite == s).sum())
        ax0.text(
            pos + n / 2 - 0.5,
            1.04,
            s,
            ha="center",
            va="bottom",
            rotation=30,
            color=TXT2 if is_control(s) else TXT,
            fontweight="bold",
            fontsize=8.5,
        )
        pos += n
        if pos < len(order):
            ax0.axvline(pos - 0.5, color=TXT2, ls=":", lw=1)
    ax0.set_ylabel("generalization above chance\n(0 = chance, 1 = perfect)", color=TXT)
    ax0.set_xlabel("problem (sorted by mean, within suite)", color=TXT)
    ax0.set_title(
        "Generalization of local minima: min-mean-max per problem",
        pad=34,
        fontweight="bold",
        color=TXT,
        loc="left",
        fontsize=11,
    )
    ax0.set_ylim(min(-0.1, float(df.min_gen.min()) - 0.05), 1.04)
    ax0.set_xlim(-1, len(order))
    ax0.set_xticks([])
    despine(ax0, grid="y")

    def violin(a, col, title, ylab):
        data = [df[df.suite == s][col].values for s in suites]
        parts = a.violinplot(data, showmedians=True, showextrema=False)
        for body, s in zip(parts["bodies"], suites):
            body.set_facecolor(color[s])
            body.set_alpha(0.3 if is_control(s) else 0.55)
        parts["cmedians"].set_color(TXT)
        for i, arr in enumerate(data, 1):
            xj = np.random.default_rng(i).normal(i, 0.04, len(arr))
            a.scatter(xj, arr, s=12, color=TXT2, alpha=0.5, zorder=4, edgecolors="none")
        a.set_xticks(range(1, len(suites) + 1))
        a.set_xticklabels(suites, rotation=45, ha="right", fontsize=8.5)
        a.set_ylabel(ylab, color=TXT)
        a.set_title(title, fontweight="bold", color=TXT, loc="left", fontsize=11)
        despine(a, grid="y")

    violin(
        ax1, "std_gen", "Spread of minima generalization (within a problem)", "std across minima"
    )
    violin(
        ax2, "plateau_frac", "Optimization time on a plateau", "fraction of Adam steps on a plateau"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)
