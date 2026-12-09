"""``generalization_vs_objective.png``: objective vs generalization discrimination on GaaB."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

from figstyle import CAT, TXT, TXT2, despine


def figure_generalization(results: Path, out: Path):
    d = pd.read_csv(results / "generalization.csv")
    from scipy.stats import spearmanr

    optcol = dict(zip(["CMAstd", "LBFGSB", "RPowell", "RealSpacePSO", "TwoPointsDE"], CAT))
    per = d.groupby(["problem", "optimizer"])[["obj_aocc", "gen_aocc"]].mean().reset_index()
    objR = per.groupby("problem")["obj_aocc"].agg(lambda s: s.max() - s.min())
    genR = per.groupby("problem")["gen_aocc"].agg(lambda s: s.max() - s.min())
    lb = d.groupby("optimizer")[["obj_aocc", "gen_aocc"]].mean()
    lb = lb.loc[lb["gen_aocc"].sort_values(ascending=False).index]
    rho = spearmanr(d.obj_aocc, d.gen_aocc).statistic

    fig, ax = plt.subplots(1, 3, figsize=(16, 5.3), gridspec_kw={"width_ratios": [0.85, 1.25, 1.1]})

    # discrimination boxplots
    bp = ax[0].boxplot(
        [objR.values, genR.values],
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=TXT, lw=1.8),
        whiskerprops=dict(color=TXT2),
        capprops=dict(color=TXT2),
        boxprops=dict(edgecolor=TXT2),
    )
    for patch, c in zip(bp["boxes"], ["#9c9c9c", CAT[0]]):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for i, arr in enumerate([objR.values, genR.values], 1):
        xj = np.random.default_rng(i).normal(i, 0.04, len(arr))
        ax[0].scatter(xj, arr, s=8, color=TXT2, alpha=0.35, zorder=4, edgecolors="none")
    ax[0].set_xticks([1, 2])
    ax[0].set_xticklabels(["Objective\nAOCC", "Generalization\nAOCC"])
    ax[0].set_ylabel("per-problem AOCC range (across 5 optimizers)", color=TXT)
    ax[0].set_title(
        "Discrimination: objective vs\ngeneralization AOCC",
        fontweight="bold",
        color=TXT,
        loc="left",
        fontsize=11,
    )
    for i, arr in zip((1, 2), (objR, genR)):
        ax[0].text(
            i,
            0.93,
            f"median {arr.median():.2f}",
            ha="center",
            fontsize=8.5,
            color=TXT2,
            transform=ax[0].get_xaxis_transform(),
        )
    ax[0].set_ylim(0, 1)
    despine(ax[0], grid="y")

    # paired leaderboard
    y = np.arange(len(lb))
    h = 0.38
    ax[1].barh(
        y + h / 2,
        lb["obj_aocc"],
        height=h,
        color="#9c9c9c",
        alpha=0.85,
        label="objective AOCC",
        zorder=3,
    )
    ax[1].barh(
        y - h / 2,
        lb["gen_aocc"],
        height=h,
        color=[optcol[o] for o in lb.index],
        label="generalization AOCC",
        zorder=3,
    )
    for yi, o in zip(y, lb.index):
        ax[1].text(
            lb.loc[o, "obj_aocc"] + 0.008,
            yi + h / 2,
            "{:.2f}".format(lb.loc[o, "obj_aocc"]),
            va="center",
            fontsize=8,
            color=TXT2,
        )
        ax[1].text(
            lb.loc[o, "gen_aocc"] + 0.008,
            yi - h / 2,
            "{:.2f}".format(lb.loc[o, "gen_aocc"]),
            va="center",
            fontsize=8,
            color=TXT,
        )
    ax[1].set_yticks(y)
    ax[1].set_yticklabels(lb.index, fontsize=9.5)
    ax[1].set_xlabel("mean AOCC", color=TXT)
    ax[1].set_xlim(0, 0.62)
    ax[1].set_title(
        "Portfolio leaderboard: objective vs generalization AOCC",
        fontweight="bold",
        color=TXT,
        loc="left",
        fontsize=11,
    )
    ax[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    ax[1].invert_yaxis()
    despine(ax[1], grid="x")

    # per-run scatter
    for o, c in optcol.items():
        sub = d[d.optimizer == o]
        ax[2].scatter(
            sub.obj_aocc,
            sub.gen_aocc,
            s=14,
            color=c,
            alpha=0.55,
            edgecolors="none",
            label=o,
            zorder=3,
        )
    ax[2].plot([0, 1], [0, 1], ls=":", color=TXT2, lw=1, zorder=2)
    ax[2].set_xlabel("objective AOCC (per run)", color=TXT)
    ax[2].set_ylabel("generalization AOCC (per run)", color=TXT)
    ax[2].set_title(
        "Objective vs generalization AOCC (per run)",
        fontweight="bold",
        color=TXT,
        loc="left",
        fontsize=11,
    )
    ax[2].text(
        0.03,
        0.87,
        f"Spearman rho = {rho:.2f}",
        transform=ax[2].transAxes,
        fontsize=9,
        color=TXT2,
    )
    ax[2].legend(frameon=False, fontsize=8, loc="lower right")
    ax[2].set_xlim(0, 1)
    ax[2].set_ylim(0, 1)
    despine(ax[2])

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)
