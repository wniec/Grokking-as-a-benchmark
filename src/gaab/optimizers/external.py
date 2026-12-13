"""Adapters for optional third-party optimizers (Nevergrad, pycma)."""

from __future__ import annotations

import numpy as np

from gaab.optimizers.base import (
    Solver,
    _BudgetedProblem,
    _finish,
    default_sigma0,
    initial_point,
)

#: Nevergrad optimizers to expose, keyed by our registry name.  Chosen for the
#: large-scale focus: NGOpt is Nevergrad's self-configuring meta-optimizer
#: (picks large-scale methods in high dimension); the rest are its explicit
#: large-scale / CMA family.  All are optional -- skipped if Nevergrad is absent.
NEVERGRAD_METHODS: dict[str, str] = {
    "ng_ngopt": "NGOpt",
    "ng_diagonal_cma": "DiagonalCMA",
    "ng_rescaled_cma": "RescaledCMA",
    "ng_cma": "CMA",
    # large-scale diagonal-covariance variants (O(n) per sample):
    "ng_sdiagonal_cma": "SDiagonalCMA",  # diagonal, zero-start, small init scale
    "ng_metamodel_diagonal_cma": "MetaModelDiagonalCMA",  # surrogate-assisted diagonal CMA
}


def make_nevergrad(method: str) -> Solver:
    """Build a solver backed by a named Nevergrad optimizer (lazy import)."""

    def solver(problem, budget, rng, x0=None, **kw):
        try:
            import nevergrad as ng
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                f"{method} requires the optional `nevergrad` package (`pip install nevergrad`)."
            ) from exc

        f = _BudgetedProblem(problem, budget)
        start = (
            initial_point(problem, rng, kw.get("x0_mode", "init"))
            if x0 is None
            else np.asarray(x0, float)
        )
        if f.unconstrained:
            param = ng.p.Array(init=start).set_mutation(sigma=default_sigma0(start))
        else:
            param = ng.p.Array(init=np.clip(start, f.lb, f.ub))
            param.set_bounds(f.lb, f.ub, method="clipping")
        opt = ng.optimizers.registry[method](parametrization=param, budget=budget)
        try:
            while f.remaining > 0:
                cand = opt.ask()
                opt.tell(cand, f(np.asarray(cand.value, dtype=float)))
        except _BudgetedProblem.Exhausted:
            pass
        return _finish(f, start)

    solver.__name__ = method
    solver.__doc__ = f"Nevergrad's {method} (optional; needs `pip install nevergrad`)."
    return solver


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
