"""Summary tables and the printed report for ``bench_atlas_compare.py``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bench_atlas_lib import ELA_META


def discrimination(aocc: pd.DataFrame, budget_col: str) -> pd.DataFrame:
    """Per-problem AOCC range across the optimizer portfolio, by suite."""
    per_prob = aocc.groupby(["suite", "problem", "optimizer"])[budget_col].mean().reset_index()
    spread = per_prob.groupby(["suite", "problem"])[budget_col].agg(best="max", worst="min")
    spread["range"] = spread["best"] - spread["worst"]
    return spread.reset_index()


def ela_separation(ela: pd.DataFrame):
    """How far GaaB sits from BBOB in standardized ELA-feature space.

    Returns (feature_table, centroid_distance_in_sd, n_features_used).
    """
    feat_cols = [c for c in ela.columns if c not in ELA_META]
    # one vector per problem (median over replicates), features that are finite everywhere
    per_prob = ela.groupby(["suite", "problem"])[feat_cols].median().reset_index()
    good = [c for c in feat_cols if per_prob[c].notna().all() and per_prob[c].std() > 1e-12]
    X = per_prob[good].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)  # standardize
    per_prob_std = per_prob[["suite", "problem"]].copy()
    suites = per_prob["suite"].to_numpy()
    names = sorted(np.unique(suites))
    centroids = {s: X[suites == s].mean(0) for s in names}
    # within-suite spread: mean member->centroid distance (the paper's "narrow range")
    spread = {
        s: float(np.mean([np.linalg.norm(x - centroids[s]) for x in X[suites == s]])) for s in names
    }
    # all pairwise centroid distances, in sd
    pairwise = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pairwise[(a, b)] = float(np.linalg.norm(centroids[a] - centroids[b]))
    return per_prob_std, pairwise, good, spread


def report(args, ela, aocc, timing, budget_col, out, seconds):
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say("=" * 70)
    say("bench-atlas: GaaB grokking suite vs BBOB")
    say("=" * 70)
    say(
        f"budget={args.budget_per_dim}xd evals, {args.reps} reps, "
        f"ela={args.ela_points if not args.no_ela else 'skipped'} pts/dim"
    )
    say(f"wall time: {seconds:.0f}s")
    say()

    # 1. discrimination
    disc = discrimination(aocc, budget_col)
    say("[1] DISCRIMINATION  (per-problem AOCC range across the 5-optimizer portfolio)")
    for suite, sub in disc.groupby("suite"):
        say(
            f"    {suite:6s}  median range={sub['range'].median():.3f}  "
            f"mean={sub['range'].mean():.3f}  "
            f"frac>0.1={100 * (sub['range'] > 0.1).mean():.0f}%  (n={len(sub)})"
        )
    say("    -> a benchmark that tells optimizers apart has a large per-problem range")
    say()

    # leaderboard per suite
    say("[1b] portfolio leaderboard (mean AOCC per optimizer, by suite)")
    lb = aocc.groupby(["suite", "optimizer"])[budget_col].mean().reset_index()
    for suite, sub in lb.groupby("suite"):
        order = sub.sort_values(budget_col, ascending=False)
        say(
            f"    {suite}: "
            + ", ".join(f"{r.optimizer}={r[budget_col]:.2f}" for _, r in order.iterrows())
        )
    say()

    # 2. ELA separation (non-redundancy)
    if not ela.empty:
        _, pairwise, used, spread = ela_separation(ela)
        say(f"[2] NON-REDUNDANCY  (ELA feature space, {len(used)} usable features)")
        say("    pairwise centroid distances (sd):")
        for (a, b), d in sorted(pairwise.items()):
            say(f"      {a:6s} <-> {b:6s} : {d:.2f}")
        say("    within-suite spread (mean member->centroid, sd):")
        for s, v in sorted(spread.items()):
            say(f"      {s:6s} : {v:.2f}")
        say(
            "    -> large between-suite distance = distinct landscape; "
            "small within-suite spread = narrow / homogeneous suite"
        )
        say()

    # 3. cost
    say("[3] COST  (microseconds per evaluation)")
    for suite, sub in timing.groupby("suite"):
        say(
            f"    {suite:6s}  median={sub['time_us'].median():.2f} us/eval  "
            f"(d median={int(sub['dimension'].median())})"
        )
    say()
    say(f"written to {out}/")
    (out / "summary.txt").write_text("\n".join(lines))
