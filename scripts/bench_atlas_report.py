"""Summary tables and the printed report for ``bench_atlas_compare.py``."""

from __future__ import annotations

import pandas as pd

from ela_space import dimension_table, separation

__all__ = ["dimension_table", "discrimination", "report"]


def discrimination(aocc: pd.DataFrame, budget_col: str) -> pd.DataFrame:
    """Per-problem AOCC range across the optimizer portfolio, by suite."""
    per_prob = aocc.groupby(["suite", "problem", "optimizer"])[budget_col].mean().reset_index()
    spread = per_prob.groupby(["suite", "problem"])[budget_col].agg(best="max", worst="min")
    spread["range"] = spread["best"] - spread["worst"]
    return spread.reset_index()


def report(args, ela, aocc, timing, budget_col, out, seconds, manifest=None):
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say("=" * 70)
    say("bench-atlas: GaaB grokking suite vs NN suites, controls and BBOB")
    say("=" * 70)
    say(
        f"budget={args.budget_per_dim}xd evals, {args.reps} reps, "
        f"ela={args.ela_points if not args.no_ela else 'skipped'} pts/dim"
    )
    say(f"wall time: {seconds:.0f}s")
    say()

    # 0. fairness: every suite at the GaaB dimensions
    if manifest is not None:
        say("[0] DIMENSION MATCHING  (each problem paired with a GaaB problem's dimension)")
        for line in dimension_table(manifest).to_string().splitlines():
            say("    " + line)
        say()

    # 1. discrimination
    disc = discrimination(aocc, budget_col)
    say("[1] DISCRIMINATION  (per-problem AOCC range across the 5-optimizer portfolio)")
    for suite, sub in disc.groupby("suite"):
        say(
            f"    {suite:13s} median range={sub['range'].median():.3f}  "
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
        sep = separation(ela)
        say(f"[2] NON-REDUNDANCY  (ELA feature space, {sep.attrs['n_features']} usable features)")
        say("    centroid distance from GaaB (sd), raw and with the log(d) trend removed;")
        say("    spread = mean member->centroid distance:")
        for suite, r in sep.sort_values("dist_from_gaab").iterrows():
            say(
                f"      {suite:13s} n={int(r.n):3d}  dist={r.dist_from_gaab:5.2f}  "
                f"dim-removed={r.dist_dim_removed:5.2f}  spread={r.spread:5.2f}"
            )
        say(
            "    -> a control near GaaB means the property it changed does not drive "
            "GaaB's distinctness; far away means it does"
        )
        say()

    # 3. cost
    say("[3] COST  (microseconds per evaluation)")
    for suite, sub in timing.groupby("suite"):
        say(
            f"    {suite:13s} median={sub['time_us'].median():.2f} us/eval  "
            f"(d median={int(sub['dimension'].median())})"
        )
    say()
    say(f"written to {out}/")
    (out / "summary.txt").write_text("\n".join(lines))
