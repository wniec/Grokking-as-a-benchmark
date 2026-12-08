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
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Problem construction
# --------------------------------------------------------------------------- #
def stratified_specs(suite, n: int):
    """``n`` specs spread evenly across the suite, sorted by (p, reg_strength)."""
    specs = sorted(suite.specs, key=lambda s: (s.p, s.reg_strength))
    if n >= len(specs):
        return specs
    idx = np.linspace(0, len(specs) - 1, n).round().astype(int)
    return [specs[i] for i in dict.fromkeys(idx)]


def gaab_problems(suite_path: str, sample: int):
    from gaab import benchatlas
    from gaab.problem import GrokkingSuite

    suite = GrokkingSuite.load(suite_path)
    chosen = stratified_specs(suite, sample)
    probs = []
    for spec in chosen:
        instance = suite.instances_for(spec)[0]
        probs.append(benchatlas.to_problem(spec, instance, suite_name="gaab"))
    return probs


def mnist_problems(sample: int):
    """Stratified MNIST-MLP problems (a non-grokking NN-training suite)."""
    if sample <= 0:
        return []
    from gaab import mnist_bench

    specs = sorted(mnist_bench.default_specs(),
                   key=lambda s: (s.n_classes, s.hidden_dim, s.activation, s.reg_strength))
    if sample < len(specs):
        idx = np.linspace(0, len(specs) - 1, sample).round().astype(int)
        specs = [specs[i] for i in dict.fromkeys(idx)]
    return [mnist_bench.to_problem(s, 1, "mnist") for s in specs]


def cornn_problems(sample: int):
    """Stratified CORNN-style regression problems (paper's suite; 41-dim)."""
    if sample <= 0:
        return []
    from gaab import cornn_bench

    specs = sorted(cornn_bench.default_specs(), key=lambda s: (s.function, s.activation))
    if sample < len(specs):
        idx = np.linspace(0, len(specs) - 1, sample).round().astype(int)
        specs = [specs[i] for i in dict.fromkeys(idx)]
    return [cornn_bench.to_problem(s, 1, "cornn") for s in specs]


def bbob_problems(fids, dims, instances):
    from bench_atlas.benchmarks import bbob

    # bench_atlas.bbob always builds all 24 functions; select by id if asked.
    probs = bbob(dimensions=list(dims), instances=list(instances))
    if fids:
        keep = set(fids)
        probs = [p for p in probs if p.id.function in keep]
    return probs


# --------------------------------------------------------------------------- #
# Analyses (thin wrappers over bench_atlas, assembling the tables aocc_table wants)
# --------------------------------------------------------------------------- #
def _id_columns(problem, replicate, global_seed, seed):
    pid = problem.id
    return {
        "problem": str(pid),
        "suite": pid.suite,
        "function": pid.function,
        "instance": pid.instance,
        "dimension": pid.dimension,
        "replicate": replicate,
        "global_seed": global_seed,
        "seed": seed,
    }


def _seed(global_seed, *parts):
    h = np.random.SeedSequence([global_seed, *[abs(hash(p)) % (2**31) for p in parts]])
    return int(h.generate_state(1)[0])


def run_ela(problems, reps, points_per_dim, global_seed, jobs):
    from bench_atlas.ela import ela_features

    def one(problem, r):
        seed = _seed(global_seed, "ela", str(problem.id), r)
        feats = ela_features(problem, seed, points_per_dimension=points_per_dim)
        return {
            **_id_columns(problem, r, global_seed, seed),
            "points_per_dimension": points_per_dim,
            **feats,
        }

    jobs_list = [(p, r) for p in problems for r in range(reps)]
    rows = _map(one, jobs_list, jobs)
    return pd.DataFrame(rows)


def run_portfolio(problems, optimizers, reps, budget_per_dim, global_seed, jobs):
    from bench_atlas.portfolio import optimize

    def one(problem, opt, r):
        seed = _seed(global_seed, "run", str(problem.id), opt, r)
        res = optimize(problem, seed, opt, budget_per_dimension=budget_per_dim)
        return {
            **_id_columns(problem, r, global_seed, seed),
            "optimizer": opt,
            "budget_per_dimension": budget_per_dim,
            "f_opt": math.nan if problem.f_opt is None else float(problem.f_opt),
            "best_f": res["best_f"],
            "curve_evaluations": res["curve_evaluations"],
            "curve_f": res["curve_f"],
        }

    jobs_list = [(p, o, r) for p in problems for o in optimizers for r in range(reps)]
    rows = _map(lambda args: one(*args), jobs_list, jobs, star=False)
    return pd.DataFrame(rows)


def run_timing(problems, global_seed):
    from bench_atlas.timing import timing_features

    rows = []
    for p in problems:
        seed = _seed(global_seed, "timing", str(p.id))
        feats = timing_features(p, seed)
        rows.append({"problem": str(p.id), "suite": p.id.suite,
                     "dimension": p.id.dimension, **feats})
    return pd.DataFrame(rows)


def _map(fn, jobs_list, jobs, star=True):
    call = (lambda a: fn(*a)) if star else fn
    if jobs == 1:
        return [call(a) for a in jobs_list]
    from joblib import Parallel, delayed

    return Parallel(n_jobs=jobs, backend="loky")(delayed(call)(a) for a in jobs_list)


# --------------------------------------------------------------------------- #
# Comparison report
# --------------------------------------------------------------------------- #
def discrimination(aocc: pd.DataFrame, budget_col: str) -> pd.DataFrame:
    """Per-problem AOCC range across the optimizer portfolio, by suite."""
    per_prob = (
        aocc.groupby(["suite", "problem", "optimizer"])[budget_col]
        .mean()
        .reset_index()
    )
    spread = per_prob.groupby(["suite", "problem"])[budget_col].agg(
        best="max", worst="min"
    )
    spread["range"] = spread["best"] - spread["worst"]
    return spread.reset_index()


def ela_separation(ela: pd.DataFrame):
    """How far GaaB sits from BBOB in standardized ELA-feature space.

    Returns (feature_table, centroid_distance_in_sd, n_features_used).
    """
    meta = {"problem", "suite", "function", "instance", "dimension",
            "replicate", "global_seed", "seed", "points_per_dimension", "f_med"}
    feat_cols = [c for c in ela.columns if c not in meta]
    # one vector per problem (median over replicates), features that are finite everywhere
    per_prob = ela.groupby(["suite", "problem"])[feat_cols].median().reset_index()
    good = [c for c in feat_cols if per_prob[c].notna().all()
            and per_prob[c].std() > 1e-12]
    X = per_prob[good].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)  # standardize
    per_prob_std = per_prob[["suite", "problem"]].copy()
    suites = per_prob["suite"].to_numpy()
    names = sorted(np.unique(suites))
    centroids = {s: X[suites == s].mean(0) for s in names}
    # within-suite spread: mean member->centroid distance (the paper's "narrow range")
    spread = {s: float(np.mean([np.linalg.norm(x - centroids[s])
                                for x in X[suites == s]])) for s in names}
    # all pairwise centroid distances, in sd
    pairwise = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairwise[(a, b)] = float(np.linalg.norm(centroids[a] - centroids[b]))
    return per_prob_std, pairwise, good, spread


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gaab-suite", default="suites/grokking_v1_robust.json")
    ap.add_argument("--gaab-sample", type=int, default=8,
                    help="stratified # of GaaB specs (one instance each)")
    ap.add_argument("--mnist-sample", type=int, default=0,
                    help="stratified # of MNIST-MLP specs (non-grokking NN suite; 0=off)")
    ap.add_argument("--cornn-sample", type=int, default=0,
                    help="stratified # of CORNN regression specs (the paper's suite; 0=off)")
    ap.add_argument("--bbob-fids", type=int, nargs="+", default=[1, 8, 15, 21])
    ap.add_argument("--bbob-dims", type=int, nargs="+", default=[40])
    ap.add_argument("--bbob-instances", type=int, nargs="+", default=[1])
    ap.add_argument("--ela-points", type=int, default=30,
                    help="ELA Sobol points per dimension (bench-atlas default 250)")
    ap.add_argument("--budget-per-dim", type=int, default=50,
                    help="portfolio evals per dimension (bench-atlas default 1000)")
    ap.add_argument("--reps", type=int, default=2,
                    help="portfolio replicates per (problem, optimizer)")
    ap.add_argument("--ela-reps", type=int, default=None,
                    help="ELA replicates per problem (default = --reps; 1 is plenty, "
                         "ELA is a stable fingerprint and slow at high dimension)")
    ap.add_argument("--optimizers", nargs="+",
                    default=["CMAstd", "LBFGSB", "RPowell", "TwoPointsDE", "RealSpacePSO"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=1,
                    help="parallel workers for the portfolio (memory-light)")
    ap.add_argument("--ela-jobs", type=int, default=None,
                    help="parallel workers for ELA (memory-HEAVY, O(n^2); "
                         "default = --jobs, but keep this small on high-dim suites)")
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

    print(f"Portfolio ({len(args.optimizers)} opt x {args.reps} reps, "
          f"{args.budget_per_dim} evals/dim) ...")
    runs = run_portfolio(problems, args.optimizers, args.reps,
                         args.budget_per_dim, args.seed, args.jobs)
    runs.to_pickle(out / "runs.pkl")

    print("AOCC ...")
    from bench_atlas.aocc import aocc_table

    ela_for_aocc = ela if not ela.empty else _fallback_ela(runs, args.ela_points)
    aocc = aocc_table(runs, ela_for_aocc,
                      budgets_per_dimension=[args.budget_per_dim],
                      ela_points_per_dimension=args.ela_points)
    aocc = aocc.merge(runs[["problem", "optimizer", "replicate", "best_f"]],
                      on=["problem", "optimizer", "replicate"], how="left")
    aocc.to_csv(out / "aocc.csv", index=False)

    report(args, ela, aocc, timing, budget_col, out, time.time() - t0)


def _fallback_ela(runs, points_per_dim):
    """If ELA was skipped, f_med from the portfolio's own best_f (coarse)."""
    med = runs.groupby("problem")["best_f"].median()
    return pd.DataFrame({"problem": med.index, "f_med": med.values * 10 + 1.0,
                         "points_per_dimension": points_per_dim})


def report(args, ela, aocc, timing, budget_col, out, seconds):
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say("=" * 70)
    say("bench-atlas: GaaB grokking suite vs BBOB")
    say("=" * 70)
    say(f"budget={args.budget_per_dim}xd evals, {args.reps} reps, "
        f"ela={args.ela_points if not args.no_ela else 'skipped'} pts/dim")
    say(f"wall time: {seconds:.0f}s")
    say()

    # 1. discrimination
    disc = discrimination(aocc, budget_col)
    say("[1] DISCRIMINATION  (per-problem AOCC range across the 5-optimizer portfolio)")
    for suite, sub in disc.groupby("suite"):
        say(f"    {suite:6s}  median range={sub['range'].median():.3f}  "
            f"mean={sub['range'].mean():.3f}  "
            f"frac>0.1={100*(sub['range']>0.1).mean():.0f}%  (n={len(sub)})")
    say("    -> a benchmark that tells optimizers apart has a large per-problem range")
    say()

    # leaderboard per suite
    say("[1b] portfolio leaderboard (mean AOCC per optimizer, by suite)")
    lb = aocc.groupby(["suite", "optimizer"])[budget_col].mean().reset_index()
    for suite, sub in lb.groupby("suite"):
        order = sub.sort_values(budget_col, ascending=False)
        say(f"    {suite}: " + ", ".join(
            f"{r.optimizer}={r[budget_col]:.2f}" for _, r in order.iterrows()))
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
        say("    -> large between-suite distance = distinct landscape; "
            "small within-suite spread = narrow / homogeneous suite")
        say()

    # 3. cost
    say("[3] COST  (microseconds per evaluation)")
    for suite, sub in timing.groupby("suite"):
        say(f"    {suite:6s}  median={sub['time_us'].median():.2f} us/eval  "
            f"(d median={int(sub['dimension'].median())})")
    say()
    say(f"written to {out}/")
    (out / "summary.txt").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
