"""Shared pieces of the bench-atlas scripts: problem builders, seeding, and runners."""

from __future__ import annotations

import math
import zlib

import numpy as np
import pandas as pd

#: Identifier / bookkeeping columns of ``ela.csv``; everything else is an ELA feature.
ELA_META = frozenset(
    {
        "problem",
        "suite",
        "function",
        "instance",
        "dimension",
        "replicate",
        "global_seed",
        "seed",
        "points_per_dimension",
        "f_med",
    }
)


def stratified_specs(suite, n: int):
    """``n`` specs spread evenly across the suite, sorted by (p, reg_strength)."""
    specs = sorted(suite.specs, key=lambda s: (s.p, s.reg_strength))
    if n >= len(specs):
        return specs
    idx = np.linspace(0, len(specs) - 1, n).round().astype(int)
    return [specs[i] for i in dict.fromkeys(idx)]


def seed_for(global_seed, *parts) -> int:
    """A seed derived from ``global_seed`` and ``parts``, identical in every process.

    Uses CRC32 rather than ``hash()``: string hashes are salted per interpreter,
    so ``hash()`` gave every run (and every parallel worker) different seeds.
    """
    words = [zlib.crc32(str(p).encode()) & 0x7FFFFFFF for p in parts]
    return int(np.random.SeedSequence([global_seed, *words]).generate_state(1)[0])


def pmap(fn, jobs_list, jobs):
    """``[fn(*args) for args in jobs_list]``, over ``jobs`` loky workers if > 1."""
    if jobs == 1:
        return [fn(*a) for a in jobs_list]
    from joblib import Parallel, delayed

    return Parallel(n_jobs=jobs, backend="loky")(delayed(fn)(*a) for a in jobs_list)


def comparison_problems(entries):
    """``bench_atlas`` problems for comparison entries, in order.

    BBOB problems are built per (dimension, instance) -- ``bench_atlas.bbob``
    always makes all 24 functions -- and the entry's function id is picked out.
    """
    from bench_atlas.benchmarks import bbob

    from gaab.comparison import entry_problem

    bbob_sets: dict[tuple[int, int], dict] = {}
    problems = []
    for e in entries:
        if e.family != "bbob":
            problems.append(entry_problem(e))
            continue
        key = (e.target_dim, e.instance)
        if key not in bbob_sets:
            built = bbob(dimensions=[e.target_dim], instances=[e.instance])
            bbob_sets[key] = {p.id.function: p for p in built}
        problems.append(bbob_sets[key][e.fid])
    return problems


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


def run_ela(problems, reps, points_per_dim, global_seed, jobs):
    from bench_atlas.ela import ela_features

    def one(problem, r):
        seed = seed_for(global_seed, "ela", str(problem.id), r)
        feats = ela_features(problem, seed, points_per_dimension=points_per_dim)
        return {
            **_id_columns(problem, r, global_seed, seed),
            "points_per_dimension": points_per_dim,
            **feats,
        }

    jobs_list = [(p, r) for p in problems for r in range(reps)]
    rows = pmap(one, jobs_list, jobs)
    return pd.DataFrame(rows)


def run_portfolio(problems, optimizers, reps, budget_per_dim, global_seed, jobs):
    from bench_atlas.portfolio import optimize

    def one(problem, opt, r):
        seed = seed_for(global_seed, "run", str(problem.id), opt, r)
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
    rows = pmap(one, jobs_list, jobs)
    return pd.DataFrame(rows)


def run_timing(problems, global_seed):
    from bench_atlas.timing import timing_features

    rows = []
    for p in problems:
        seed = seed_for(global_seed, "timing", str(p.id))
        # Warm up first: the NN suites build their dataset lazily on the first call,
        # which would otherwise be billed as evaluation cost to them and not to BBOB.
        p(np.full((1, p.dimension), 0.5))
        feats = timing_features(p, seed)
        rows.append(
            {"problem": str(p.id), "suite": p.id.suite, "dimension": p.id.dimension, **feats}
        )
    return pd.DataFrame(rows)
