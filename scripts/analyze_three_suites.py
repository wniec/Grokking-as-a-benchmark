#!/usr/bin/env python
"""Compare GaaB (grokking) vs MNIST-MLP (non-grokking NN) vs BBOB in ELA space.

Follows Malan & Mu~noz (GECCO '25): a 2D projection of ELA features coloured by
suite, within-suite spread (their "narrow range" observation), the ReLU-vs-Tanh
split (their dominant differentiator), and violin plots of the features that most
separate the suites.  The question: is GaaB distinct from a *generic* NN task, or
only from BBOB?

    python scripts/analyze_three_suites.py --results results/bench_atlas_3suite
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import f_oneway  # noqa: E402

from bench_atlas_lib import ELA_META  # noqa: E402
from figstyle import GRID, TXT, TXT2  # noqa: E402

# group -> colour (dataviz slots); NN suites split by activation (the paper's finding)
COL = {
    "gaab": "#257de0",
    "mnist-relu": "#00b894",
    "mnist-tanh": "#008a17",
    "cornn-relu": "#6a4ce2",
    "cornn-tanh": "#9887ef",
    "bbob-d40": "#f2a600",
    "bbob-d160": "#ec4647",
}
MARK = {
    "gaab": "o",
    "mnist-relu": "D",
    "mnist-tanh": "D",
    "cornn-relu": "P",
    "cornn-tanh": "P",
    "bbob-d40": "^",
    "bbob-d160": "s",
}


def _activation_map():
    import sys

    sys.path.insert(0, "src")
    from gaab.cornn_bench import default_specs as cornn_specs
    from gaab.mnist_bench import default_specs as mnist_specs

    m = {s.stable_id: s.activation for s in mnist_specs()}
    m.update({s.stable_id: s.activation for s in cornn_specs()})
    return m


def load(results: Path):
    ela = pd.read_csv(results / "ela.csv")
    feats = [c for c in ela.columns if c not in ELA_META]
    pp = ela.groupby(["suite", "problem", "function", "dimension"])[feats].median().reset_index()
    good = [c for c in feats if pp[c].notna().all() and pp[c].std() > 1e-12]
    act = _activation_map()

    def grp(r):
        if r.suite in ("mnist", "cornn"):
            return f"{r.suite}-" + act.get(r.function, "relu")
        if r.suite == "bbob":
            return f"bbob-d{r.dimension}"
        return "gaab"

    pp["grp"] = pp.apply(grp, axis=1)
    return pp, good


def analyse(pp, good):
    X = pp[good].to_numpy(float)
    Xs = (X - X.mean(0)) / X.std(0)
    U, S, Vt = np.linalg.svd(Xs - Xs.mean(0), full_matrices=False)
    pc = (Xs - Xs.mean(0)) @ Vt[:2].T
    var = (S**2 / np.sum(S**2))[:2] * 100
    pp = pp.assign(pc1=pc[:, 0], pc2=pc[:, 1])

    grp = pp["grp"].to_numpy()
    cen = {g: Xs[grp == g].mean(0) for g in np.unique(grp)}
    spread = {
        g: float(np.mean([np.linalg.norm(x - cen[g]) for x in Xs[grp == g]]))
        for g in np.unique(grp)
    }
    suite = pp["suite"].to_numpy()
    suites = sorted(np.unique(suite))
    scen = {s: Xs[suite == s].mean(0) for s in suites}

    def d(a, b, c):
        return float(np.linalg.norm(c[a] - c[b]))

    pair = {}
    for i, a in enumerate(suites):  # between-suite centroid distances
        for b in suites[i + 1 :]:
            pair[(a, b)] = d(a, b, scen)
    for s in ("mnist", "cornn"):  # within-suite activation split
        if {f"{s}-relu", f"{s}-tanh"} <= set(cen):
            pair[(f"{s}-relu", f"{s}-tanh")] = d(f"{s}-relu", f"{s}-tanh", cen)

    rows = []
    for f in good:
        groups = [pp[pp.suite == s][f].values for s in suites]
        rows.append((f, f_oneway(*groups).statistic))
    top = [f for f, _ in sorted(rows, key=lambda x: -x[1])]
    return pp, var, spread, pair, top, suites


def figure(pp, var, spread, top, suites, out: Path):
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": TXT2})
    fig = plt.figure(figsize=(16, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.7, 1, 1])
    axM = fig.add_subplot(gs[0])
    axV1 = fig.add_subplot(gs[1])
    axV2 = fig.add_subplot(gs[2])

    label = {
        "gaab": "GaaB (grokking)",
        "mnist-relu": "MNIST-MLP ReLU",
        "mnist-tanh": "MNIST-MLP Tanh",
        "cornn-relu": "CORNN ReLU",
        "cornn-tanh": "CORNN Tanh",
        "bbob-d40": "BBOB d=40",
        "bbob-d160": "BBOB d=160",
    }
    present = list(pp["grp"].unique())
    pref = ["bbob-d40", "bbob-d160", "cornn-relu", "cornn-tanh", "mnist-relu", "mnist-tanh", "gaab"]
    draw_order = [g for g in pref if g in present] + [g for g in present if g not in pref]
    for g in draw_order:
        s = pp[pp.grp == g]
        axM.scatter(
            s.pc1,
            s.pc2,
            c=COL[g],
            marker=MARK[g],
            s=46,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
            label=label[g],
        )
    axM.set_xlabel(f"PC1 ({var[0]:.0f}% of ELA variance)", color=TXT)
    axM.set_ylabel(f"PC2 ({var[1]:.0f}%)", color=TXT)
    axM.set_title(
        "ELA feature space (PCA) by benchmark suite",
        fontweight="bold",
        color=TXT,
        loc="left",
        fontsize=11.5,
    )
    axM.legend(frameon=False, fontsize=8.5, loc="best")
    for sp in ("top", "right"):
        axM.spines[sp].set_visible(False)
    axM.grid(True, color=GRID, lw=0.8, zorder=0)
    axM.set_axisbelow(True)

    sorder = [s for s in ["gaab", "mnist", "cornn", "bbob"] if s in suites]
    scol = {"gaab": "#257de0", "mnist": "#00b894", "cornn": "#6a4ce2", "bbob": "#f2a600"}
    slabel = {"gaab": "GaaB", "mnist": "MNIST", "cornn": "CORNN", "bbob": "BBOB"}
    for ax, feat in ((axV1, top[0]), (axV2, top[1])):
        data = [pp[pp.suite == s][feat].values for s in sorder]
        parts = ax.violinplot(data, showmedians=True, showextrema=False)
        for pc_, s in zip(parts["bodies"], sorder):
            pc_.set_facecolor(scol[s])
            pc_.set_alpha(0.55)
        parts["cmedians"].set_color(TXT)
        for i, s in enumerate(sorder, 1):
            arr = pp[pp.suite == s][feat].values
            xj = np.random.default_rng(i).normal(i, 0.04, len(arr))
            ax.scatter(xj, arr, s=7, color=TXT2, alpha=0.4, zorder=4, edgecolors="none")
        ax.set_xticks(range(1, len(sorder) + 1))
        ax.set_xticklabels([slabel[s] for s in sorder])
        ax.set_ylabel(feat, color=TXT, fontsize=9)
        ax.set_title(
            f"ELA feature by suite: {feat}", fontweight="bold", color=TXT, loc="left", fontsize=10.5
        )
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(True, axis="y", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/bench_atlas_3suite")
    args = ap.parse_args()
    r = Path(args.results)
    pp, good = load(r)
    pp, var, spread, pair, top, suites = analyse(pp, good)

    print(f"usable ELA features: {len(good)}   PC1/PC2: {var[0]:.0f}% / {var[1]:.0f}%")
    print("pairwise centroid distance (sd):")
    for (a, b), v in sorted(pair.items()):
        print(f"  {a:12s} <-> {b:12s} : {v:.2f}")
    print("within-group spread (sd):")
    for g, v in sorted(spread.items()):
        print(f"  {g:12s} : {v:.2f}  (n={(pp.grp == g).sum()})")
    print("top separating features:", ", ".join(top[:4]))
    figure(pp, var, spread, top, suites, r / "suite_landscape.png")


if __name__ == "__main__":
    main()
