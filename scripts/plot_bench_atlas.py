#!/usr/bin/env python
"""Generate the bench-atlas comparison figures from results/bench_atlas/*.csv.

Reads the tables written by ``bench_atlas_compare.py`` (``ela.csv``, ``aocc.csv``)
and ``bench_atlas_generalization.py`` (``generalization.csv``) and writes:

* ``bench_atlas_verdict.png`` -- ELA landscape map (PCA) + optimizer discrimination,
  GaaB vs BBOB (non-redundancy + discrimination).
* ``generalization_vs_objective.png`` -- objective vs generalization discrimination
  on GaaB, the paired leaderboard, and the per-run obj/gen scatter.

By preference, figures carry NO title/header text: meaning lives in axis labels,
legends, and small in-plot annotations.

    uv run python scripts/plot_bench_atlas.py --results results/bench_atlas
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
# dataviz categorical slots (validated); identity also carried by direct labels.
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#008a17"]
ELA_META = {"problem", "suite", "function", "instance", "dimension", "replicate",
            "global_seed", "seed", "points_per_dimension", "f_med"}


def _despine(ax, grid="both"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid in ("both", "x"):
        ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    if grid in ("both", "y"):
        ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def _ela_pca(ela: pd.DataFrame):
    feats = [c for c in ela.columns if c not in ELA_META]
    pp = ela.groupby(["suite", "problem", "dimension"])[feats].median().reset_index()
    good = [c for c in feats if pp[c].notna().all() and pp[c].std() > 1e-12]
    X = pp[good].to_numpy(float)
    Xs = (X - X.mean(0)) / X.std(0)
    U, S, Vt = np.linalg.svd(Xs - Xs.mean(0), full_matrices=False)
    pc = (Xs - Xs.mean(0)) @ Vt[:2].T
    var = (S**2 / np.sum(S**2))[:2] * 100
    pp = pp.assign(pc1=pc[:, 0], pc2=pc[:, 1])
    pp["grp"] = pp.apply(
        lambda r: "GaaB" if r.suite == "gaab" else f"BBOB d={r.dimension}", axis=1
    )
    return pp, var


def figure_verdict(results: Path, out: Path):
    # This is the GaaB-vs-BBOB verdict; other suites (MNIST/CORNN) go in
    # analyze_three_suites.py, so restrict to gaab+bbob here.
    ela = pd.read_csv(results / "ela.csv")
    ela = ela[ela["suite"].isin(["gaab", "bbob"])]
    aocc = pd.read_csv(results / "aocc.csv")
    aocc = aocc[aocc["suite"].isin(["gaab", "bbob"])]
    pp, var = _ela_pca(ela)

    col = {"GaaB": CAT[0], "BBOB d=40": CAT[3], "BBOB d=160": "#ec4647"}
    mark = {"GaaB": "o", "BBOB d=40": "^", "BBOB d=160": "s"}

    bcol = [c for c in aocc.columns if c.startswith("aocc_")][0]
    per = aocc.groupby(["suite", "problem", "optimizer"])[bcol].mean().reset_index()
    rng = per.groupby(["suite", "problem"])[bcol].agg(
        lambda s: s.max() - s.min()
    ).reset_index(name="range")

    fig, (axP, axD) = plt.subplots(1, 2, figsize=(13.5, 5.8),
                                   gridspec_kw={"width_ratios": [1.5, 1]})

    for grp in ["BBOB d=40", "BBOB d=160", "GaaB"]:
        sub = pp[pp.grp == grp]
        axP.scatter(sub.pc1, sub.pc2, c=col[grp], marker=mark[grp], s=46, alpha=0.8,
                    edgecolors="white", linewidths=0.6, zorder=3, label=grp)
    axP.set_xlabel(f"PC1 ({var[0]:.0f}% of ELA variance)", color=TXT)
    axP.set_ylabel(f"PC2 ({var[1]:.0f}%)", color=TXT)
    axP.set_title("ELA feature space (PCA): GaaB vs BBOB",
                  fontweight="bold", color=TXT, loc="left", fontsize=11.5)
    axP.legend(frameon=False, fontsize=9, loc="best")
    _despine(axP)
    g = pp[pp.grp == "GaaB"]
    axP.annotate("48 grokking problems:\ndistinct, tight cluster\n(spread 1.1 sd vs BBOB 3.6-4.6)",
                 xy=(g.pc1.mean(), g.pc2.mean()), xytext=(0.03, 0.06),
                 textcoords="axes fraction", fontsize=8.3, color=col["GaaB"],
                 arrowprops=dict(arrowstyle="->", color=col["GaaB"], lw=1))

    order = ["gaab", "bbob"]
    data = [rng[rng.suite == s]["range"].values for s in order]
    bp = axD.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                     medianprops=dict(color=TXT, lw=1.6), whiskerprops=dict(color=TXT2),
                     capprops=dict(color=TXT2), boxprops=dict(edgecolor=TXT2))
    for patch, s in zip(bp["boxes"], order):
        patch.set_facecolor(CAT[0] if s == "gaab" else CAT[3])
        patch.set_alpha(0.55)
    for i, s in enumerate(order, 1):
        arr = rng[rng.suite == s]["range"].values
        xj = np.random.default_rng(i).normal(i, 0.04, len(arr))
        axD.scatter(xj, arr, s=7, color=TXT2, alpha=0.35, zorder=4, edgecolors="none")
    axD.axhline(0.1, color=TXT2, ls="--", lw=1)
    axD.set_xticks([1, 2])
    axD.set_xticklabels(["GaaB\n(n=%d)" % (rng.suite == "gaab").sum(),
                         "BBOB\n(n=%d)" % (rng.suite == "bbob").sum()])
    axD.set_ylabel("per-problem AOCC range (5-optimizer portfolio)", color=TXT)
    axD.set_title("Optimizer discrimination: GaaB vs BBOB",
                  fontweight="bold", color=TXT, loc="left", fontsize=11.5)
    for i, s in zip((1, 2), order):
        sub = rng[rng.suite == s]["range"]
        axD.text(i, 0.93, "median %.2f\n%d%%>0.1" % (sub.median(), 100 * (sub > 0.1).mean()),
                 ha="center", fontsize=8, color=TXT2, transform=axD.get_xaxis_transform())
    _despine(axD, grid="y")

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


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

    fig, ax = plt.subplots(1, 3, figsize=(16, 5.3),
                           gridspec_kw={"width_ratios": [0.85, 1.25, 1.1]})

    # discrimination boxplots
    bp = ax[0].boxplot([objR.values, genR.values], widths=0.55, patch_artist=True,
                       showfliers=False, medianprops=dict(color=TXT, lw=1.8),
                       whiskerprops=dict(color=TXT2), capprops=dict(color=TXT2),
                       boxprops=dict(edgecolor=TXT2))
    for patch, c in zip(bp["boxes"], ["#9c9c9c", CAT[0]]):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    for i, arr in enumerate([objR.values, genR.values], 1):
        xj = np.random.default_rng(i).normal(i, 0.04, len(arr))
        ax[0].scatter(xj, arr, s=8, color=TXT2, alpha=0.35, zorder=4, edgecolors="none")
    ax[0].set_xticks([1, 2])
    ax[0].set_xticklabels(["Objective\nAOCC", "Generalization\nAOCC"])
    ax[0].set_ylabel("per-problem AOCC range (across 5 optimizers)", color=TXT)
    ax[0].set_title("Discrimination: objective vs\ngeneralization AOCC",
                    fontweight="bold", color=TXT, loc="left", fontsize=11)
    for i, arr in zip((1, 2), (objR, genR)):
        ax[0].text(i, 0.93, "median %.2f" % arr.median(), ha="center", fontsize=8.5,
                   color=TXT2, transform=ax[0].get_xaxis_transform())
    ax[0].set_ylim(0, 1)
    _despine(ax[0], grid="y")

    # paired leaderboard
    y = np.arange(len(lb))
    h = 0.38
    ax[1].barh(y + h / 2, lb["obj_aocc"], height=h, color="#9c9c9c", alpha=0.85,
               label="objective AOCC", zorder=3)
    ax[1].barh(y - h / 2, lb["gen_aocc"], height=h,
               color=[optcol[o] for o in lb.index], label="generalization AOCC", zorder=3)
    for yi, o in zip(y, lb.index):
        ax[1].text(lb.loc[o, "obj_aocc"] + 0.008, yi + h / 2, "%.2f" % lb.loc[o, "obj_aocc"],
                   va="center", fontsize=8, color=TXT2)
        ax[1].text(lb.loc[o, "gen_aocc"] + 0.008, yi - h / 2, "%.2f" % lb.loc[o, "gen_aocc"],
                   va="center", fontsize=8, color=TXT)
    ax[1].set_yticks(y)
    ax[1].set_yticklabels(lb.index, fontsize=9.5)
    ax[1].set_xlabel("mean AOCC", color=TXT)
    ax[1].set_xlim(0, 0.62)
    ax[1].set_title("Portfolio leaderboard: objective vs generalization AOCC",
                    fontweight="bold", color=TXT, loc="left", fontsize=11)
    ax[1].legend(frameon=False, fontsize=8.5, loc="lower right")
    ax[1].invert_yaxis()
    _despine(ax[1], grid="x")

    # per-run scatter
    for o, c in optcol.items():
        sub = d[d.optimizer == o]
        ax[2].scatter(sub.obj_aocc, sub.gen_aocc, s=14, color=c, alpha=0.55,
                      edgecolors="none", label=o, zorder=3)
    ax[2].plot([0, 1], [0, 1], ls=":", color=TXT2, lw=1, zorder=2)
    ax[2].set_xlabel("objective AOCC (per run)", color=TXT)
    ax[2].set_ylabel("generalization AOCC (per run)", color=TXT)
    ax[2].set_title("Objective vs generalization AOCC (per run)",
                    fontweight="bold", color=TXT, loc="left", fontsize=11)
    ax[2].text(0.03, 0.87, "Spearman rho = %.2f" % rho, transform=ax[2].transAxes,
               fontsize=9, color=TXT2)
    ax[2].legend(frameon=False, fontsize=8, loc="lower right")
    ax[2].set_xlim(0, 1)
    ax[2].set_ylim(0, 1)
    _despine(ax[2])

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/bench_atlas",
                    help="folder with ela.csv / aocc.csv / generalization.csv")
    args = ap.parse_args()
    r = Path(args.results)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans",
                         "axes.edgecolor": TXT2})
    if (r / "ela.csv").exists() and (r / "aocc.csv").exists():
        figure_verdict(r, r / "bench_atlas_verdict.png")
    if (r / "generalization.csv").exists():
        figure_generalization(r, r / "generalization_vs_objective.png")


if __name__ == "__main__":
    main()
