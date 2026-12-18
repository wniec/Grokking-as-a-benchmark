#!/usr/bin/env python
"""Re-score the bench-atlas portfolio on GaaB by *generalization*, not objective.

bench-atlas scores a run by the area over its **objective** convergence curve.
For grokking the question is whether the optimizer's solution *generalizes*, so
this replays the exact same portfolio runs (same optimizers, seeds, and budget as
``bench_atlas_compare.py``, hence identical trajectories) and, at every objective
improvement, also records the **train and held-out test accuracy** of the new best
point (via :func:`gaab.benchatlas.accuracy_probe`).  Each run is then scored three
ways on identical data:

* ``obj_aocc`` -- bench-atlas's normalized AOCC over the objective curve.
* ``gen_aocc`` -- area under the test-accuracy-at-current-best-objective curve,
  in [0, 1] (how high and how fast the chosen solution generalizes).
* ``grokking_strength`` -- test accuracy gained well after the training set was
  fit (:func:`gaab.analysis.grokking_metrics`), with ``t_fit``, ``t_gen``,
  ``grokking_delay`` and ``grokked``.

The raw curves go to ``<out stem>_runs.pkl``, so a new per-run metric does not
need another cluster run.  ``scripts/discrimination.py`` tests which of these
scores tell the optimizers apart.

The point is to compare GaaB's **objective discrimination** (does the suite tell
optimizers apart by f?) with its **generalization discrimination** (does it tell
them apart by whether they grok?).  GaaB only -- BBOB has no test set.

    uv run python scripts/bench_atlas_generalization.py \
        --gaab-sample 48 --budget-per-dim 300 --reps 3 \
        --ela results/bench_atlas/ela.csv --jobs 48 \
        --out results/bench_atlas/generalization.csv
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bench_atlas_lib import pmap, seed_for, stratified_specs


def run_with_generalization(problem, probe, seed, optimizer, budget_per_dim):
    """Mirror bench_atlas.portfolio.optimize, recording accuracies at improvements.

    The ask/tell loop and seeding are identical to ``optimize`` so the objective
    trajectory reproduces exactly; the only addition is a train/test-accuracy
    probe of each new best point.
    """
    import nevergrad as ng
    from bench_atlas.portfolio import optimizer_class, unit_box

    d = problem.dimension
    budget = budget_per_dim * d
    param = unit_box(d)
    param.random_state = np.random.RandomState(seed)
    inst = optimizer_class(optimizer)(parametrization=param, budget=budget, num_workers=1)

    best = math.inf
    ce, cf, ctr, ct = [], [], [], []
    evaluations = 0
    for ev in range(1, budget + 1):
        try:
            cand = inst.ask()
        except ng.errors.NevergradEarlyStopping:
            break
        f = float(problem(cand.value[np.newaxis, :])[0])
        inst.tell(cand, f)
        evaluations = ev
        if f < best:
            best = f
            x = np.asarray(cand.value, dtype=float)
            train, test = probe(x[np.newaxis, :])[0]
            ce.append(ev)
            cf.append(f)
            ctr.append(float(train))
            ct.append(float(test))
    return {
        "curve_evaluations": ce,
        "curve_f": cf,
        "curve_train": ctr,
        "curve_test": ct,
        "best_f": best,
        "final_test": ct[-1] if ct else float("nan"),
        "best_test": max(ct) if ct else float("nan"),
        "evaluations": evaluations,
        "budget_per_dimension": budget_per_dim,
    }


def gen_aocc(curve_evaluations, curve_test, budget):
    """Area under the test-accuracy-at-current-best-objective curve, in [0, 1]."""
    from bench_atlas.portfolio import best_so_far

    arr = best_so_far(curve_evaluations, curve_test, budget)
    return float(np.nan_to_num(arr, nan=0.0).mean())


def grokking(row, budget):
    """:func:`gaab.analysis.grokking_metrics` of one recorded run."""
    from gaab import analysis as an

    curves = (row[f"curve_{c}"] for c in ("evaluations", "f", "train", "test"))
    history = [
        SimpleNamespace(evaluations=e, objective=f, train_accuracy=tr, test_accuracy=te)
        for e, f, tr, te in zip(*curves)
    ]
    return an.grokking_metrics(an.segments_from_history(history, budget, math.inf))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--gaab-suite", default="suites/grokking_v1_robust.json")
    ap.add_argument("--gaab-sample", type=int, default=48)
    ap.add_argument("--budget-per-dim", type=int, default=300)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument(
        "--optimizers",
        nargs="+",
        default=["CMAstd", "LBFGSB", "RPowell", "TwoPointsDE", "RealSpacePSO"],
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--ela",
        default="results/bench_atlas/ela.csv",
        help="ela.csv from the compare run, for per-problem f_med",
    )
    ap.add_argument("--ela-points", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default="results/bench_atlas/generalization.csv")
    args = ap.parse_args()

    from gaab import benchatlas
    from gaab.problem import GrokkingSuite

    suite = GrokkingSuite.load(args.gaab_suite)
    specs = stratified_specs(suite, args.gaab_sample)
    print(f"GaaB: {len(specs)} specs")

    # one problem + generalization probe per spec (first curated instance)
    problems, probes, meta = [], [], []
    for spec in specs:
        inst = suite.instances_for(spec)[0]
        problems.append(benchatlas.to_problem(spec, inst, "gaab"))
        probes.append(benchatlas.accuracy_probe(spec, inst))
        meta.append((str(problems[-1].id), problems[-1].dimension))

    # f_med per problem from the ELA table (median over replicates at ela_points)
    ela = pd.read_csv(args.ela)
    ela = ela[ela["points_per_dimension"] == args.ela_points]
    f_med = ela.groupby("problem")["f_med"].median()

    # run every (problem, optimizer, replicate) with the compare run's seeds
    jobs_list = []
    for i, (p, _probe) in enumerate(zip(problems, probes)):
        for opt in args.optimizers:
            for r in range(args.reps):
                seed = seed_for(args.seed, "run", str(p.id), opt, r)
                jobs_list.append((i, opt, r, seed))

    def one(i, opt, r, seed):
        res = run_with_generalization(problems[i], probes[i], seed, opt, args.budget_per_dim)
        pid, dim = meta[i]
        return {
            "problem": pid,
            "dimension": dim,
            "optimizer": opt,
            "replicate": r,
            "seed": seed,
            **res,
        }

    print(
        f"running {len(jobs_list)} GaaB runs ({len(args.optimizers)} opt x "
        f"{args.reps} reps x {len(problems)} problems), {args.jobs} workers ..."
    )
    rows = pmap(one, jobs_list, args.jobs)

    # f_opt per problem = best objective any run of that problem reached
    df = pd.DataFrame(rows)
    # Save the raw curves first: they are the expensive part.
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out_path.with_name(f"{out_path.stem}_runs.pkl"))
    f_opt = df.groupby("problem")["best_f"].min()

    out_rows = []
    for row in rows:
        pid = row["problem"]
        budget = row["budget_per_dimension"] * row["dimension"]
        fm = float(f_med.get(pid, np.nan))
        fo = float(f_opt[pid])
        obj = _obj_aocc(row["curve_evaluations"], row["curve_f"], fo, fm, budget)
        gen = gen_aocc(row["curve_evaluations"], row["curve_test"], budget)
        out_rows.append(
            {
                "problem": pid,
                "dimension": row["dimension"],
                "optimizer": row["optimizer"],
                "replicate": row["replicate"],
                "obj_aocc": obj,
                "gen_aocc": gen,
                "final_test": row["final_test"],
                "best_test": row["best_test"],
                "best_f": row["best_f"],
                "f_opt": fo,
                "f_med": fm,
                **grokking(row, budget),
            }
        )

    out = pd.DataFrame(out_rows)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}  ({len(out)} rows)")
    _report(out)


def _obj_aocc(ce, cf, f_opt, f_med, budget):
    from bench_atlas.aocc import normalized_aocc

    return normalized_aocc(ce, cf, f_opt, f_med, budget)


def _report(out):
    def spread(col):
        per = out.groupby(["problem", "optimizer"])[col].mean().reset_index()
        rng = per.groupby("problem")[col].agg(lambda s: s.max() - s.min())
        return rng

    obj, gen, grok = spread("obj_aocc"), spread("gen_aocc"), spread("grokking_strength")
    print("\n=== discrimination (per-problem range across the 5-optimizer portfolio) ===")
    print(
        f"  OBJECTIVE  : median range={obj.median():.3f}  mean={obj.mean():.3f}  "
        f"frac>0.1={100 * (obj > 0.1).mean():.0f}%"
    )
    print(
        f"  GENERALIZE : median range={gen.median():.3f}  mean={gen.mean():.3f}  "
        f"frac>0.1={100 * (gen > 0.1).mean():.0f}%"
    )
    print(
        f"  GROKKING   : median range={grok.median():.3f}  mean={grok.mean():.3f}  "
        f"frac>0.1={100 * (grok > 0.1).mean():.0f}%"
    )
    print("  (ranges include seed noise; scripts/discrimination.py tests against it)")
    lb_o = out.groupby("optimizer")["obj_aocc"].mean().sort_values(ascending=False)
    lb_g = out.groupby("optimizer")["gen_aocc"].mean().sort_values(ascending=False)
    print("\n  objective leaderboard:  " + ", ".join(f"{k}={v:.2f}" for k, v in lb_o.items()))
    print("  generalize leaderboard: " + ", ".join(f"{k}={v:.2f}" for k, v in lb_g.items()))
    by_opt = out.groupby("optimizer")[["grokking_strength", "grokked"]].mean()
    print(
        "  grokking strength (rate): "
        + ", ".join(
            f"{k}={r.grokking_strength:.2f} ({100 * r.grokked:.0f}%)"
            for k, r in by_opt.sort_values("grokking_strength", ascending=False).iterrows()
        )
    )
    print(
        f"\n  mean final test accuracy: {out['final_test'].mean():.3f}  "
        f"(generalized>=0.95: {100 * (out['final_test'] >= 0.95).mean():.0f}% of runs)"
    )


if __name__ == "__main__":
    main()
