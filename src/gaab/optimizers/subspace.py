"""Subspace methods: run a full-covariance CMA in a low-dimensional slice of the
weight space, so the per-step cost is O(k^2) in the slice dimension k << n
rather than O(n^2).  Two slices: a random *linear* embedding (REMBO-style) and
axis-aligned coordinate *blocks* (block-coordinate descent).  Both are a bet
that the grokking direction lives in a low-dimensional subspace -- the empirical
question these optimizers put to the suite.
"""

from __future__ import annotations

import math

import numpy as np

from gaab.optimizers.base import (
    _BudgetedProblem,
    _finish,
    default_sigma0,
    initial_point,
)
from gaab.optimizers.cma import _cma_core


def _subspace_dim(n: int, requested: int | None) -> int:
    if requested is not None:
        return int(max(1, min(n, requested)))
    return int(min(n, max(8, round(2.0 * math.sqrt(n)))))


def random_subspace_cma(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    subspace_dim: int | None = None,
    restart_evals: int | None = None,
    **kw,
) -> np.ndarray:
    """CMA-ES in a random linear subspace, redrawn and recentered (REMBO-style).

    Each round draws an orthonormal ``n x k`` embedding ``A`` (``k`` from
    :func:`_subspace_dim`), runs a short full-CMA over ``z`` with
    ``x = center + A z``, then recenters on the best and draws a fresh subspace.
    Cost is O(k^2) per step, so it scales to large ``n`` while still adapting a
    full covariance *inside* each slice.
    """
    f = _BudgetedProblem(problem, budget)
    n = problem.meta_data.n_variables
    center = (
        initial_point(problem, rng, kw.get("x0_mode", "init"))
        if x0 is None
        else np.asarray(x0, float).copy()
    )
    k = _subspace_dim(n, subspace_dim)
    per = int(restart_evals or max(30 * k, 300))
    sigma = default_sigma0(center)

    try:
        f(center)
        while f.remaining > 0:
            before = f.used
            A, _ = np.linalg.qr(rng.standard_normal((n, k)))  # orthonormal columns
            A = A[:, :k]
            best_z = _cma_core(
                lambda z, c=center, A=A: f(c + A @ z),
                np.zeros(k),
                sigma,
                rng,
                max_evals=min(per, f.remaining),
            )
            center = np.clip(center + A @ best_z, f.lb, f.ub)
            if f.used == before:  # budget tail too small for a full generation
                break
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, center)


def block_coordinate_cma(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    block_size: int | None = None,
    block_evals: int | None = None,
    **kw,
) -> np.ndarray:
    """Block-coordinate CMA-ES: optimize random axis-aligned coordinate blocks.

    Each sweep shuffles the coordinates, partitions them into blocks of ``b``
    (from :func:`_subspace_dim`), and runs a short full-CMA on each block with
    the rest of the vector frozen.  An axis-aligned counterpart to
    :func:`random_subspace_cma`: also O(b^2) per step, but the subspaces are the
    coordinate subspaces rather than random linear ones.
    """
    f = _BudgetedProblem(problem, budget)
    n = problem.meta_data.n_variables
    x = (
        initial_point(problem, rng, kw.get("x0_mode", "init"))
        if x0 is None
        else np.asarray(x0, float).copy()
    )
    b = _subspace_dim(n, block_size)
    per = int(block_evals or max(30 * b, 300))

    try:
        f(x)
        while f.remaining > 0:
            sweep_start = f.used
            perm = rng.permutation(n)
            for s in range(0, n, b):
                if f.remaining <= 0:
                    break
                idx = perm[s : s + b]
                lo, hi = f.lb[idx], f.ub[idx]

                def evaluate(sub, idx=idx, lo=lo, hi=hi):
                    trial = x.copy()
                    trial[idx] = np.clip(sub, lo, hi)
                    return f(trial)

                best = _cma_core(
                    evaluate,
                    x[idx].copy(),
                    default_sigma0(x),
                    rng,
                    max_evals=min(per, f.remaining),
                )
                x[idx] = np.clip(best, lo, hi)
            if f.used == sweep_start:  # a whole sweep bought nothing: stop
                break
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, x)
