#!/usr/bin/env python
"""Which metrics tell the optimizers apart -- and does grokking strength?

A per-problem range across optimizers is positive even for identical optimizers,
because every mean over a few seeds is noisy.  So each metric is compared with
that noise, on the same runs:

* **Suite level.**  Mean per-problem range of the optimizer means, against the
  range left after shuffling the optimizer labels within each problem
  (``excess_range``, ``p_value``), and the share of problems whose own range
  beats 95% of its shuffles (about 5% would by chance).
* **Pair level.**  Wilcoxon signed-rank test over problems for every optimizer
  pair, Holm-corrected within the metric.

Metrics: objective AOCC, generalization (test-accuracy) AOCC, grokking strength
and grokking rate (:func:`gaab.analysis.grokking_metrics`).  Grokking strength
separates optimizers by *behaviour*, it does not rank them: an optimizer that
generalizes immediately is good, and has strength 0.

Reads ``generalization.csv`` (bench-atlas portfolio) or ``runs.csv``
(``gaab.cli run``) from the results folder and writes ``discrimination.csv``,
``discrimination_pairs.csv`` and ``discrimination.png`` there.

    uv run --extra analysis python scripts/discrimination.py --results results/atlas
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = {
    "obj_aocc": "Objective AOCC",
    "gen_aocc": "Generalization AOCC",
    "grokking_strength": "Grokking strength",
    "grokked": "Grokking rate",
}
#: ``runs.csv`` (gaab.runner) names -> the names used here.
RUNNER_COLUMNS = {
    "aocc_objective": "obj_aocc",
    "aocc_test_accuracy": "gen_aocc",
    "run": "replicate",
}
ALPHA = 0.05


def load_runs(results: Path) -> pd.DataFrame:
    """One row per run, with a ``block`` column naming its (problem, instance)."""
    for name in ("generalization.csv", "runs.csv"):
        if (results / name).exists():
            runs = pd.read_csv(results / name).rename(columns=RUNNER_COLUMNS)
            break
    else:
        sys.exit(f"no generalization.csv or runs.csv in {results}")
    runs["block"] = runs["problem"].astype(str)
    if "instance" in runs:
        runs["block"] += "_i" + runs["instance"].astype(str)
    return runs


def to_array(runs: pd.DataFrame, metric: str) -> np.ndarray:
    """``(block, optimizer, replicate)`` values; blocks with missing runs are dropped."""
    table = runs.pivot(index="block", columns=["optimizer", "replicate"], values=metric)
    table = table.astype(float).sort_index(axis=1)
    complete = table.dropna()
    if len(complete) < len(table):
        print(f"{metric}: dropped {len(table) - len(complete)} of {len(table)} incomplete problems")
    n_opt = runs["optimizer"].nunique()
    if complete.empty or table.shape[1] % n_opt:
        raise ValueError(f"{metric}: need the same replicates for every optimizer")
    return complete.to_numpy().reshape(len(complete), n_opt, -1)


def _ranges(values: np.ndarray) -> np.ndarray:
    return np.ptp(values.mean(axis=2), axis=1)


def suite_test(values: np.ndarray, n_perm: int = 2000, seed: int = 0) -> dict[str, float]:
    """Observed optimizer range against shuffled optimizer labels."""
    rng = np.random.default_rng(seed)
    observed = _ranges(values)
    flat = values.reshape(len(values), -1)
    null = np.array(
        [_ranges(rng.permuted(flat, axis=1).reshape(values.shape)) for _ in range(n_perm)]
    )
    means = null.mean(axis=1)
    # The tolerance keeps ties (frequent for a 0/1 metric) from counting as wins.
    return {
        "n_problems": len(values),
        "mean_range": observed.mean(),
        "null_range": means.mean(),
        "null_hi": np.quantile(means, 0.95),
        "excess_range": observed.mean() - means.mean(),
        "p_value": (1 + np.sum(means >= observed.mean() - 1e-12)) / (n_perm + 1),
        "frac_problems_separated": np.mean(observed > np.quantile(null, 0.95, axis=0) + 1e-12),
    }


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    stepped = p[order] * (len(p) - np.arange(len(p)))
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(np.maximum.accumulate(stepped), 1.0)
    return adjusted


def pair_tests(runs: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Paired test per optimizer pair; instances of one problem are averaged first."""
    from scipy.stats import wilcoxon

    means = runs.assign(value=runs[metric].astype(float)).pivot_table(
        index="problem", columns="optimizer", values="value"
    )
    rows = []
    for a, b in combinations(means.columns, 2):
        diff = (means[a] - means[b]).dropna().round(12)
        p = float(wilcoxon(diff).pvalue) if (diff != 0).any() else 1.0
        rows.append(
            {
                "metric": metric,
                "optimizer_a": a,
                "optimizer_b": b,
                "mean_difference": diff.mean(),
                "p_value": p,
            }
        )
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_value"])
    out["separated"] = out["p_holm"] < ALPHA
    return out


def _optimizer_means(runs: pd.DataFrame, metric: str, n_boot: int = 2000) -> pd.DataFrame:
    """Mean per optimizer with a 95% bootstrap interval over problems."""
    table = (
        runs.assign(value=runs[metric].astype(float))
        .pivot_table(index="problem", columns="optimizer", values="value")
        .dropna()
    )
    x = table.to_numpy()
    picks = np.random.default_rng(0).integers(0, len(x), size=(n_boot, len(x)))
    lo, hi = np.quantile(x[picks].mean(axis=1), [0.025, 0.975], axis=0)
    return pd.DataFrame({"mean": x.mean(axis=0), "lo": lo, "hi": hi}, index=table.columns)


def figure(runs: pd.DataFrame, suite: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from figstyle import CAT, TXT, TXT2, despine

    metrics = list(suite["metric"])
    fig, axes = plt.subplots(
        1,
        len(metrics) + 1,
        figsize=(4.6 + 2.7 * len(metrics), 4.2),
        gridspec_kw={"width_ratios": [1.5] + [1] * len(metrics)},
        layout="constrained",
    )

    ax = axes[0]
    y = np.arange(len(metrics))
    ax.hlines(y, suite["null_range"], suite["mean_range"], color="#c9c9c9", lw=2, zorder=2)
    ax.scatter(
        suite["null_range"],
        y,
        s=60,
        facecolor="white",
        edgecolor=TXT2,
        lw=1.6,
        zorder=3,
        label="shuffled labels (seed noise)",
    )
    ax.scatter(suite["mean_range"], y, s=64, color=CAT[0], zorder=4, label="observed")
    for yi, r in zip(y, suite.itertuples()):
        ax.annotate(
            f"p={r.p_value:.2g}, {100 * r.frac_problems_separated:.0f}% of problems",
            (r.null_range, yi),
            xytext=(0, 9),
            textcoords="offset points",
            fontsize=8,
            color=TXT2,
        )
    ax.set_yticks(y, [METRICS[m] for m in metrics])
    ax.set_ylim(len(metrics) - 0.5, -0.9)
    ax.set_xlim(0, 1.15 * max(suite["mean_range"].max(), suite["null_range"].max(), 0.1))
    ax.set_xlabel("mean per-problem range across optimizers", color=TXT)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    despine(ax, grid="x")

    # One optimizer order in every panel, so rows can be compared across metrics.
    order = _optimizer_means(runs, metrics[0])["mean"].sort_values(ascending=False).index
    for k, (ax, metric) in enumerate(zip(axes[1:], metrics)):
        m = _optimizer_means(runs, metric).loc[order]
        yy = np.arange(len(m))
        ax.hlines(yy, m["lo"], m["hi"], color=CAT[0], lw=2, zorder=3)
        ax.scatter(m["mean"], yy, s=50, color=CAT[0], zorder=4)
        ax.set_yticks(yy, order if k == 0 else [""] * len(m))
        ax.set_ylim(len(m) - 0.5, -0.5)
        ax.set_xlim(0, max(1.1 * m["hi"].max(), 0.05))
        ax.set_xlabel(f"{METRICS[metric]}\n(mean, 95% CI)", color=TXT)
        despine(ax, grid="x")

    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--results", default="results/atlas")
    ap.add_argument("--permutations", type=int, default=2000)
    args = ap.parse_args()

    results = Path(args.results)
    runs = load_runs(results)
    metrics = [m for m in METRICS if m in runs]
    if "grokking_strength" not in metrics:
        print(
            "NOTE: these runs have no grokking_strength (recorded before training accuracy "
            "was tracked), so grokking is not tested. Regenerate the runs to add it."
        )
        metrics = [m for m in metrics if m != "grokked"]

    suite = pd.DataFrame(
        [{"metric": m, **suite_test(to_array(runs, m), args.permutations)} for m in metrics]
    )
    pairs = pd.concat([pair_tests(runs, m) for m in metrics], ignore_index=True)
    counts = pairs.groupby("metric")["separated"].agg(["sum", "size"])
    suite["pairs_separated"] = suite["metric"].map(counts["sum"])
    suite["n_pairs"] = suite["metric"].map(counts["size"])

    suite.to_csv(results / "discrimination.csv", index=False)
    pairs.to_csv(results / "discrimination_pairs.csv", index=False)
    figure(runs, suite, results / "discrimination.png")

    print("\n=== does each metric separate the optimizers beyond seed noise? ===")
    print(suite.round(4).to_string(index=False))
    if "grokking_strength" in metrics:
        sep = pairs.pivot(
            index=["optimizer_a", "optimizer_b"], columns="metric", values="separated"
        )
        only = sep[sep["grokking_strength"] & ~sep[["obj_aocc", "gen_aocc"]].any(axis=1)]
        names = ", ".join(f"{a} vs {b}" for a, b in only.index) or "none"
        print(f"\npairs separated by grokking strength but by neither AOCC: {names}")
    print(f"\nwrote discrimination.csv, discrimination_pairs.csv, discrimination.png to {results}/")


if __name__ == "__main__":
    main()
