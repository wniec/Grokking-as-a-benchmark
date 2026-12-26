"""Reference optimizers, all speaking the same IOH-problem interface.

Every optimizer has the signature::

    solver(problem, budget, rng, x0=None, **kwargs) -> np.ndarray

``problem`` is any callable IOH real problem (``GrokkingProblem`` in practice),
``budget`` is a hard cap on function evaluations, and the return value is the
best point found.  Nothing here reads the objective's internals, so a
third-party algorithm can be dropped in by registering it in ``OPTIMIZERS``.

The exceptions are the gradient-based methods ``adam``, ``lbfgs`` and ``bfgs``: they *do*
use the analytic gradients, and are included precisely so the plots show how much of the
gap to grokking is inherent to the landscape rather than to black-box search.
"""

from __future__ import annotations

from gaab.optimizers.base import (
    Solver,
    default_sigma0,
    initial_point,
    problem_bounds,
)
from gaab.optimizers.cma import cma_es
from gaab.optimizers.external import pycma_es
from gaab.optimizers.simple import (
    adam,
    bfgs,
    differential_evolution,
    lbfgs,
    local_random_search,
    pso,
    random_search,
)

#: Name -> solver. Extend this to benchmark your own optimizer.
OPTIMIZERS: dict[str, Solver] = {
    "adam": adam,
    "lbfgs": lbfgs,
    "bfgs": bfgs,
    "cma_es": cma_es,
    "pycma_es": pycma_es,
    "pso": pso,
    "de": differential_evolution,
    "local_random_search": local_random_search,
    "random_search": random_search,
}

#: The optimizers the comparison runs.
DEFAULT_BENCHMARK_OPTIMIZERS: tuple[str, ...] = ("adam", "lbfgs", "cma_es")

#: Methods that use gradients; excluded from black-box-only comparisons.
GRADIENT_BASED = frozenset({"adam", "lbfgs", "bfgs"})

#: Methods that converge and stop before the budget is spent.  The runner scores
#: them over the full budget, holding the final incumbent, so that stopping
#: early does not shorten the horizon their AOCC is computed on.
STOPS_EARLY = frozenset({"lbfgs", "bfgs"})

#: Optimizers that need an optional third-party package.
OPTIONAL_OPTIMIZERS = frozenset({"pycma_es"})


def get_optimizer(name: str) -> Solver:
    if name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer {name!r}; choose from {sorted(OPTIMIZERS)}.")
    return OPTIMIZERS[name]


__all__ = [
    "DEFAULT_BENCHMARK_OPTIMIZERS",
    "GRADIENT_BASED",
    "OPTIMIZERS",
    "OPTIONAL_OPTIMIZERS",
    "STOPS_EARLY",
    "Solver",
    "adam",
    "bfgs",
    "cma_es",
    "default_sigma0",
    "differential_evolution",
    "get_optimizer",
    "initial_point",
    "lbfgs",
    "local_random_search",
    "problem_bounds",
    "pso",
    "pycma_es",
    "random_search",
]
