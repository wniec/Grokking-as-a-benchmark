#!/usr/bin/env python
"""Compare GaaB with the other NN suites, the controls and BBOB in ELA space.

Follows Malan & Mu~noz (GECCO '25): a 2D projection of ELA features coloured by
suite, within-suite spread (their "narrow range" observation), the ReLU-vs-Tanh
split (their dominant differentiator), and the features that most separate the
suites.  The questions: is GaaB distinct from a *generic* NN task, and is that
distinctness *grokking* -- or only its ``quad`` activation, its architecture, or
its dimension?

Every suite is paired to the GaaB dimensions (``problems.csv``), and distances are
reported both raw and with the ``log(dimension)`` trend removed, so dimension
cannot pass for a suite difference.  Writes ``suite_landscape.png`` and
``suite_separation.csv`` (its table view).

    python scripts/analyze_suites.py --results results/atlas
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

from ela_space import KEY, dimension_table, per_problem, separation, standardized  # noqa: E402
from figstyle import (  # noqa: E402
    GRID,
    SUITE_COLORS,
    SUITE_LABELS,
    SUITE_MARKERS,
    SUITE_ORDER,
    TXT,
    TXT2,
    despine,
    family,
    is_control,
)


def load(results: Path):
    """Per-problem ELA table joined to the comparison manifest (if present)."""
    ela = pd.read_csv(results / "ela.csv")
    pp, good = per_problem(ela)
    manifest_path = results / "problems.csv"
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else None
    if manifest is not None:
        pp = pp.merge(manifest[KEY + ["activation", "rel_dev"]], on=KEY, how="left")
    else:  # results from before dimension matching: nothing to pair against
        print("WARNING: no problems.csv -- suites were NOT dimension-matched in this run")
        pp["activation"] = ""
    return pp, good, manifest


def activation_splits(pp, good):
    """Within each NN suite, ReLU-vs-Tanh centroid distance (the paper's finding)."""
    X = standardized(pp, good)
    out = {}
    for suite in sorted(set(pp.suite)):
        m = (pp.suite == suite).to_numpy()
        acts = pp.activation.to_numpy()
        if {"relu", "tanh"} <= set(acts[m]):
            a, b = X[m & (acts == "relu")].mean(0), X[m & (acts == "tanh")].mean(0)
            out[suite] = float(np.linalg.norm(a - b))
    return out


def top_features(pp, good, suites):
    rows = [(f, f_oneway(*[pp[pp.suite == s][f].values for s in suites]).statistic) for f in good]
    return [f for f, _ in sorted(rows, key=lambda r: -r[1])]


def _pca(pp, good):
    Xs = standardized(pp, good)
    _, S, Vt = np.linalg.svd(Xs - Xs.mean(0), full_matrices=False)
    pc = (Xs - Xs.mean(0)) @ Vt[:2].T
    return pc, (S**2 / np.sum(S**2))[:2] * 100


def figure(pp, good, sep, out: Path):
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": TXT2})
    fig, (axM, axD, axS) = plt.subplots(
        1, 3, figsize=(18, 6), gridspec_kw={"width_ratios": [1.5, 1.15, 1]}
    )

    # A. ELA map of the main suites (controls are summarized in panel B).
    main = pp[~pp.suite.map(is_control)].reset_index(drop=True)
    pc, var = _pca(main, good)
    for s in [s for s in SUITE_ORDER if s in set(main.suite)][::-1]:
        m = (main.suite == s).to_numpy()
        axM.scatter(
            pc[m, 0],
            pc[m, 1],
            c=SUITE_COLORS[s],
            marker=SUITE_MARKERS[s],
            s=46,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
            label=SUITE_LABELS[s],
        )
    axM.set_xlabel(f"PC1 ({var[0]:.0f}% of ELA variance)", color=TXT)
    axM.set_ylabel(f"PC2 ({var[1]:.0f}%)", color=TXT)
    axM.set_title(
        "ELA feature space (PCA), dimension-matched suites",
        fontweight="bold",
        color=TXT,
        loc="left",
        fontsize=11,
    )
    handles, labels = axM.get_legend_handles_labels()
    axM.legend(handles[::-1], labels[::-1], frameon=False, fontsize=8.5, loc="best")
    despine(axM)

    # B. Distance of every suite and control from the GaaB centroid.
    order = sep.drop(index="gaab").sort_values("dist_from_gaab")
    y = np.arange(len(order))
    for yi, (suite, r) in zip(y, order.iterrows()):
        c, mk = SUITE_COLORS.get(family(suite), TXT2), SUITE_MARKERS.get(family(suite), "o")
        axD.plot([r.dist_dim_removed, r.dist_from_gaab], [yi, yi], color=GRID, lw=2, zorder=1)
        axD.scatter(
            r.dist_from_gaab,
            yi,
            color=c,
            marker=mk,
            s=60,
            zorder=3,
            edgecolors="white",
            linewidths=0.8,
        )
        axD.scatter(
            r.dist_dim_removed,
            yi,
            facecolors="none",
            edgecolors=c,
            marker=mk,
            s=60,
            linewidths=1.4,
            zorder=3,
        )
    axD.set_yticks(y)
    axD.set_yticklabels([f"{s}  (n={int(r.n)})" for s, r in order.iterrows()], fontsize=8.5)
    for t, s in zip(axD.get_yticklabels(), order.index):
        t.set_color(TXT2 if is_control(s) else TXT)
    axD.set_xlabel("centroid distance from GaaB (sd)   ● raw   ○ log(d) trend removed", color=TXT)
    axD.set_title(
        "How far each suite / control sits from GaaB",
        fontweight="bold",
        color=TXT,
        loc="left",
        fontsize=11,
    )
    despine(axD, grid="x")

    # C. The fairness check itself: every suite's dimensions.
    suites = [s for s in SUITE_ORDER if s in set(pp.suite)]
    suites += sorted(s for s in set(pp.suite) if s not in suites)
    for i, s in enumerate(suites):
        d = pp[pp.suite == s]["dimension"].to_numpy()
        xj = np.random.default_rng(i).normal(0, 0.06, len(d))
        axS.scatter(
            np.full(len(d), i) + xj,
            d,
            s=12,
            color=SUITE_COLORS.get(family(s), TXT2),
            marker=SUITE_MARKERS.get(family(s), "o"),
            alpha=0.7,
            edgecolors="none",
        )
    axS.set_xticks(range(len(suites)))
    axS.set_xticklabels(suites, rotation=60, ha="right", fontsize=8)
    axS.set_ylabel("search dimension", color=TXT)
    axS.set_title(
        "Dimensions per suite (matched to GaaB)",
        fontweight="bold",
        color=TXT,
        loc="left",
        fontsize=11,
    )
    despine(axS, grid="y")

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results/atlas")
    args = ap.parse_args()
    r = Path(args.results)
    pp, good, manifest = load(r)

    if manifest is not None:
        print("dimension matching (vs the paired GaaB problem):")
        print(dimension_table(manifest).to_string(), "\n")
    sep = separation(pd.read_csv(r / "ela.csv"))
    print(f"usable ELA features: {len(good)}")
    print("distance from GaaB (sd), raw / dimension trend removed, and within-suite spread:")
    print(sep.sort_values("dist_from_gaab").round(2).to_string(), "\n")
    sep.to_csv(r / "suite_separation.csv")

    for suite, d in activation_splits(pp, good).items():
        print(f"ReLU <-> Tanh within {suite:13s}: {d:.2f} sd")
    main_suites = [s for s in SUITE_ORDER if s in set(pp.suite)]
    if len(main_suites) > 1:
        print(
            "top separating features (main suites):",
            ", ".join(top_features(pp, good, main_suites)[:4]),
        )
    figure(pp, good, sep, r / "suite_landscape.png")


if __name__ == "__main__":
    main()
