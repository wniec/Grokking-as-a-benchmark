#!/usr/bin/env python
"""Measure the GaaB grokking suite with ``bench-atlas``, next to BBOB.

`bench-atlas <https://github.com/helix-agh/bench-atlas>`_ is a tool for judging a
*novel* continuous black-box benchmark: it runs the same battery of analyses --
ELA landscape features, an optimizer portfolio scored by normalized AOCC, and
evaluation cost -- over any ``list[bench_atlas.problems.Problem]``.  GaaB already
adapts its problems to that type (:mod:`gaab.benchatlas`), so this script scores
the grokking suite and BBOB *in the same space* and answers three questions a
new benchmark has to answer:

1. **Is it non-redundant?**  Do GaaB's ELA features land somewhere BBOB does not,
   or is grokking just a reparametrization of a function BBOB already has?
2. **Does it discriminate?**  Does the 5-optimizer portfolio spread out on GaaB
   (per-problem AOCC range) the way a useful benchmark must?
3. **What does it cost?**  Wall-clock per evaluation, the price of using it.

The sizes are all flags, so the same script runs a quick local pilot and the
full Ares job.  Outputs (one folder):

    <out>/ela.csv      one row per (problem, replicate): f_med + all ELA features
    <out>/runs.pkl     one row per (problem, optimizer, replicate): best-so-far curve
    <out>/aocc.csv     normalized AOCC per run (bench_atlas.aocc.aocc_table)
    <out>/timing.csv   seconds per evaluation, per problem
    <out>/summary.txt  the three answers, printed

Run (pilot):
    uv run --python 3.12 python scripts/bench_atlas_compare.py \
        --gaab-sample 8 --bbob-fids 1 8 15 21 --bbob-dims 40 \
        --ela-points 30 --budget-per-dim 50 --reps 2 --out results/bench_atlas_pilot
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from bench_atlas_lib import (
    bbob_problems,
    cornn_problems,
    gaab_problems,
    mnist_problems,
    run_ela,
    run_portfolio,
    run_timing,
)
from bench_atlas_report import report


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--gaab-suite", default="suites/grokking_v1_robust.json")
    ap.add_argument(
        "--gaab-sample", type=int, default=8, help="stratified # of GaaB specs (one instance each)"
    )
    ap.add_argument(
        "--mnist-sample",
        type=int,
        default=0,
        help="stratified # of MNIST-MLP specs (non-grokking NN suite; 0=off)",
    )
    ap.add_argument(
        "--cornn-sample",
        type=int,
        default=0,
        help="stratified # of CORNN regression specs (the paper's suite; 0=off)",
    )
    ap.add_argument("--bbob-fids", type=int, nargs="+", default=[1, 8, 15, 21])
    ap.add_argument("--bbob-dims", type=int, nargs="+", default=[40])
    ap.add_argument("--bbob-instances", type=int, nargs="+", default=[1])
    ap.add_argument(
        "--ela-points",
        type=int,
        default=30,
        help="ELA Sobol points per dimension (bench-atlas default 250)",
    )
    ap.add_argument(
        "--budget-per-dim",
        type=int,
        default=50,
        help="portfolio evals per dimension (bench-atlas default 1000)",
    )
    ap.add_argument(
        "--reps", type=int, default=2, help="portfolio replicates per (problem, optimizer)"
    )
    ap.add_argument(
        "--ela-reps",
        type=int,
        default=None,
        help="ELA replicates per problem (default = --reps; 1 is plenty, "
        "ELA is a stable fingerprint and slow at high dimension)",
    )
    ap.add_argument(
        "--optimizers",
        nargs="+",
        default=["CMAstd", "LBFGSB", "RPowell", "TwoPointsDE", "RealSpacePSO"],
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--jobs", type=int, default=1, help="parallel workers for the portfolio (memory-light)"
    )
    ap.add_argument(
        "--ela-jobs",
        type=int,
        default=None,
        help="parallel workers for ELA (memory-HEAVY, O(n^2); "
        "default = --jobs, but keep this small on high-dim suites)",
    )
    ap.add_argument("--no-ela", action="store_true")
    ap.add_argument("--out", default="results/bench_atlas")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Building problems ...")
    g = gaab_problems(args.gaab_suite, args.gaab_sample)
    m = mnist_problems(args.mnist_sample)
    c = cornn_problems(args.cornn_sample)
    b = bbob_problems(args.bbob_fids, args.bbob_dims, args.bbob_instances)
    problems = g + m + c + b
    print(f"  GaaB:  {len(g)} problems (d={sorted({p.dimension for p in g})})")
    if m:
        print(f"  MNIST: {len(m)} problems (d={sorted({p.dimension for p in m})})")
    if c:
        print(f"  CORNN: {len(c)} problems (d={sorted({p.dimension for p in c})})")
    print(f"  BBOB:  {len(b)} problems (d={sorted({p.dimension for p in b})})")

    budget_col = f"aocc_{args.budget_per_dim}d"

    t0 = time.time()
    print("Timing (cost per evaluation) ...")
    timing = run_timing(problems, args.seed)
    timing.to_csv(out / "timing.csv", index=False)

    ela = pd.DataFrame()
    if not args.no_ela:
        ela_jobs = args.ela_jobs if args.ela_jobs is not None else args.jobs
        ela_reps = args.ela_reps if args.ela_reps is not None else args.reps
        print(f"ELA ({args.ela_points} pts/dim x {ela_reps} reps, {ela_jobs} workers) ...")
        ela = run_ela(problems, ela_reps, args.ela_points, args.seed, ela_jobs)
        ela.to_csv(out / "ela.csv", index=False)

    print(
        f"Portfolio ({len(args.optimizers)} opt x {args.reps} reps, "
        f"{args.budget_per_dim} evals/dim) ..."
    )
    runs = run_portfolio(
        problems, args.optimizers, args.reps, args.budget_per_dim, args.seed, args.jobs
    )
    runs.to_pickle(out / "runs.pkl")

    print("AOCC ...")
    from bench_atlas.aocc import aocc_table

    ela_for_aocc = ela if not ela.empty else _fallback_ela(runs, args.ela_points)
    aocc = aocc_table(
        runs,
        ela_for_aocc,
        budgets_per_dimension=[args.budget_per_dim],
        ela_points_per_dimension=args.ela_points,
    )
    aocc = aocc.merge(
        runs[["problem", "optimizer", "replicate", "best_f"]],
        on=["problem", "optimizer", "replicate"],
        how="left",
    )
    aocc.to_csv(out / "aocc.csv", index=False)

    report(args, ela, aocc, timing, budget_col, out, time.time() - t0)


def _fallback_ela(runs, points_per_dim):
    """If ELA was skipped, f_med from the portfolio's own best_f (coarse)."""
    med = runs.groupby("problem")["best_f"].median()
    return pd.DataFrame(
        {
            "problem": med.index,
            "f_med": med.values * 10 + 1.0,
            "points_per_dimension": points_per_dim,
        }
    )


if __name__ == "__main__":
    main()
