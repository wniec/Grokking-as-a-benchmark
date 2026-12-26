"""Adapter for the reference ``cma`` package (optional)."""

from __future__ import annotations

import numpy as np

from gaab.optimizers.base import (
    _BudgetedProblem,
    _finish,
    default_sigma0,
    initial_point,
)


def pycma_es(problem, budget: int, rng: np.random.Generator, x0=None, sigma0=None, **kw):
    """Adapter for the reference ``cma`` package, when it is installed."""
    try:
        import cma
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("pycma_es requires the optional `cma` package.") from exc

    f = _BudgetedProblem(problem, budget)
    start = (
        initial_point(problem, rng, kw.get("x0_mode", "init"))
        if x0 is None
        else np.asarray(x0, float)
    )
    sigma = float(sigma0 if sigma0 is not None else default_sigma0(start))
    opts = {"maxfevals": budget, "seed": int(rng.integers(1, 1 << 30)), "verbose": -9}
    if not f.unconstrained:
        opts["bounds"] = [list(f.lb), list(f.ub)]
    es = cma.CMAEvolutionStrategy(list(start), sigma, opts)
    try:
        while not es.stop() and f.remaining > 0:
            xs = es.ask()
            es.tell(xs, [f(x) for x in xs])
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, start)
