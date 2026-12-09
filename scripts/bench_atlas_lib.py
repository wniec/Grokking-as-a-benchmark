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

    specs = sorted(
        mnist_bench.default_specs(),
        key=lambda s: (s.n_classes, s.hidden_dim, s.activation, s.reg_strength),
    )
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
        feats = timing_features(p, seed)
        rows.append(
            {"problem": str(p.id), "suite": p.id.suite, "dimension": p.id.dimension, **feats}
        )
    return pd.DataFrame(rows)
