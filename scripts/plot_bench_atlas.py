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

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench_atlas_gen_figure import figure_generalization  # noqa: E402
from bench_atlas_lib import ELA_META  # noqa: E402
from figstyle import SUITE_COLORS, SUITE_MARKERS, TXT, TXT2, despine  # noqa: E402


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
    pp["grp"] = np.where(pp["suite"] == "gaab", "GaaB", "BBOB")
    return pp, var, Xs


def figure_verdict(results: Path, out: Path):
    # This is the GaaB-vs-BBOB verdict; the other suites and controls go in
    # analyze_suites.py, so restrict to gaab+bbob here.
    ela = pd.read_csv(results / "ela.csv")
    ela = ela[ela["suite"].isin(["gaab", "bbob"])]
    aocc = pd.read_csv(results / "aocc.csv")
    aocc = aocc[aocc["suite"].isin(["gaab", "bbob"])]
    pp, var, Xs = _ela_pca(ela)

    # BBOB is dimension-matched to GaaB (see gaab.comparison), so it is one group.
    col = {"GaaB": SUITE_COLORS["gaab"], "BBOB": SUITE_COLORS["bbob"]}
    mark = {"GaaB": SUITE_MARKERS["gaab"], "BBOB": SUITE_MARKERS["bbob"]}
    grp = pp["grp"].to_numpy()
    spread = {
        g: float(np.mean(np.linalg.norm(Xs[grp == g] - Xs[grp == g].mean(0), axis=1))) for g in col
    }

    bcol = [c for c in aocc.columns if c.startswith("aocc_")][0]
    per = aocc.groupby(["suite", "problem", "optimizer"])[bcol].mean().reset_index()
    rng = (
        per.groupby(["suite", "problem"])[bcol]
        .agg(lambda s: s.max() - s.min())
        .reset_index(name="range")
    )

    fig, (axP, axD) = plt.subplots(
        1, 2, figsize=(13.5, 5.8), gridspec_kw={"width_ratios": [1.5, 1]}
    )

    for g in ["BBOB", "GaaB"]:
        sub = pp[pp.grp == g]
        axP.scatter(
            sub.pc1,
            sub.pc2,
            c=col[g],
            marker=mark[g],
            s=46,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
            label=g,
        )
    axP.set_xlabel(f"PC1 ({var[0]:.0f}% of ELA variance)", color=TXT)
    axP.set_ylabel(f"PC2 ({var[1]:.0f}%)", color=TXT)
    axP.set_title(
        "ELA feature space (PCA): GaaB vs BBOB",
        fontweight="bold",
        color=TXT,
        loc="left",
        fontsize=11.5,
    )
    axP.legend(frameon=False, fontsize=9, loc="best")
    despine(axP)
    g = pp[pp.grp == "GaaB"]
    axP.annotate(
        f"{(grp == 'GaaB').sum()} grokking problems\n"
        f"(spread {spread['GaaB']:.1f} sd vs BBOB {spread['BBOB']:.1f})",
        xy=(g.pc1.mean(), g.pc2.mean()),
        xytext=(0.03, 0.06),
        textcoords="axes fraction",
        fontsize=8.3,
        color=col["GaaB"],
        arrowprops=dict(arrowstyle="->", color=col["GaaB"], lw=1),
    )

    order = ["gaab", "bbob"]
    data = [rng[rng.suite == s]["range"].values for s in order]
    bp = axD.boxplot(
        data,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=TXT, lw=1.6),
        whiskerprops=dict(color=TXT2),
        capprops=dict(color=TXT2),
        boxprops=dict(edgecolor=TXT2),
    )
    for patch, s in zip(bp["boxes"], order):
        patch.set_facecolor(SUITE_COLORS[s])
        patch.set_alpha(0.55)
    for i, s in enumerate(order, 1):
        arr = rng[rng.suite == s]["range"].values
        xj = np.random.default_rng(i).normal(i, 0.04, len(arr))
        axD.scatter(xj, arr, s=7, color=TXT2, alpha=0.35, zorder=4, edgecolors="none")
    axD.axhline(0.1, color=TXT2, ls="--", lw=1)
    axD.set_xticks([1, 2])
    axD.set_xticklabels(
        [f"GaaB\n(n={(rng.suite == 'gaab').sum()})", f"BBOB\n(n={(rng.suite == 'bbob').sum()})"]
    )
    axD.set_ylabel("per-problem AOCC range (5-optimizer portfolio)", color=TXT)
    axD.set_title(
        "Optimizer discrimination: GaaB vs BBOB",
        fontweight="bold",
        color=TXT,
        loc="left",
        fontsize=11.5,
    )
    for i, s in zip((1, 2), order):
        sub = rng[rng.suite == s]["range"]
        axD.text(
            i,
            0.93,
            f"median {sub.median():.2f}\n{int(100 * (sub > 0.1).mean())}%>0.1",
            ha="center",
            fontsize=8,
            color=TXT2,
            transform=axD.get_xaxis_transform(),
        )
    despine(axD, grid="y")

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--results",
        default="results/bench_atlas",
        help="folder with ela.csv / aocc.csv / generalization.csv",
    )
    args = ap.parse_args()
    r = Path(args.results)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": TXT2})
    if (r / "ela.csv").exists() and (r / "aocc.csv").exists():
        figure_verdict(r, r / "bench_atlas_verdict.png")
    if (r / "generalization.csv").exists():
        figure_generalization(r, r / "generalization_vs_objective.png")


if __name__ == "__main__":
    main()
