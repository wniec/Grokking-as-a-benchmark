"""Reference optimizers, all speaking the same IOH-problem interface.

Every optimizer has the signature::

    solver(problem, budget, rng, x0=None, **kwargs) -> np.ndarray

``problem`` is any callable IOH real problem (``GrokkingProblem`` in practice),
``budget`` is a hard cap on function evaluations, and the return value is the
best point found.  Nothing here reads the objective's internals, so a
third-party algorithm can be dropped in by registering it in ``OPTIMIZERS``.

The exceptions are the gradient-based references ``adam`` and ``bfgs``: they *do*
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
from gaab.optimizers.base import (
    _BudgetedProblem as _BudgetedProblem,  # re-exported for subspace wrappers/tests
)
from gaab.optimizers.cma import cma_es, sep_cma_es
from gaab.optimizers.external import NEVERGRAD_METHODS, make_nevergrad, pycma_es
from gaab.optimizers.limited_memory import lm_cma_es, lm_ma_es
from gaab.optimizers.lowdim import LOW_DIM_OPTIMIZERS
from gaab.optimizers.simple import (
    adam,
    bfgs,
    differential_evolution,
    local_random_search,
    pso,
    random_search,
    separable_nes,
)
from gaab.optimizers.subspace import block_coordinate_cma, random_subspace_cma

#: Name -> solver. Extend this to benchmark your own optimizer.
OPTIMIZERS: dict[str, Solver] = {
    "random_search": random_search,
    "local_random_search": local_random_search,
    "cma_es": cma_es,
    "sep_cma_es": sep_cma_es,
    "lm_cma_es": lm_cma_es,
    "lm_ma_es": lm_ma_es,
    "sep_nes": separable_nes,
    "pso": pso,
    "de": differential_evolution,
    "random_subspace_cma": random_subspace_cma,
    "block_coordinate_cma": block_coordinate_cma,
    "pycma_es": pycma_es,
    "adam": adam,
    "bfgs": bfgs,
}

# Optional Nevergrad-backed large-scale methods; registered by name so they show
# up in `--list` and the sweep everywhere, but they raise (and callers skip) if
# Nevergrad is not installed.
OPTIMIZERS.update({name: make_nevergrad(ng_name) for name, ng_name in NEVERGRAD_METHODS.items()})

# Methods built around low-dimensional structure in the search (learned or
# random subspaces, low-rank covariance) plus the OpenAI-ES / TuRBO baselines;
# see :mod:`gaab.optimizers.lowdim`.
OPTIMIZERS.update(LOW_DIM_OPTIMIZERS)

#: The low-dimensional-structure methods, by name.
LOW_DIMENSIONAL = frozenset(LOW_DIM_OPTIMIZERS)

#: The optimizers the shipped experiment runs.  ``de`` and the uniform
#: ``random_search`` floor are deliberately excluded: on this suite both sit at
#: the bottom on every metric and never approach a grokking transition, so they
#: only pad the campaign.  ``local_random_search`` (the (1+1) hill climber) is
#: kept as the cheap baseline that actually moves.
DEFAULT_BENCHMARK_OPTIMIZERS: tuple[str, ...] = (
    "adam",
    "lm_cma_es",
    "lm_ma_es",
    "sep_cma_es",
    "cma_es",
    "pso",
    "local_random_search",
    # low-dimensional structure (vkd_cma_es is left out: it needs `cma`)
    "openai_es",
    "guided_es",
    "rm_es",
    "mmes",
    "pca_cma_es",
    "remeda",
    "x_rego",
    "turbo",
    "baxus",
)

#: Methods that use gradients; excluded from black-box-only comparisons.
GRADIENT_BASED = frozenset({"adam", "bfgs"})

#: Methods that converge and stop before the budget is spent.  The runner scores
#: them over the full budget, holding the final incumbent, so that stopping
#: early does not shorten the horizon their AOCC is computed on.
STOPS_EARLY = frozenset({"bfgs"})

#: Methods that optimize a low-dimensional *slice* of the weight space at a
#: time -- a random linear embedding or an axis-aligned coordinate block -- and
#: so cost O(k^2) in the slice dimension k << n.  A subset of LARGE_SCALE, but
#: with a different contract from the covariance-ES family: they do not consume
#: the budget exactly (whole generations only) and are not meant to drive a
#: sphere to machine precision, so the behavioural tests treat them apart.
SUBSPACE = frozenset({"random_subspace_cma", "block_coordinate_cma"})

#: Methods designed for high dimension: limited-memory, diagonal, or diagonal +
#: rank-one covariance, costing O(n) or O(m n) per sample instead of full
#: CMA-ES's O(n^2).  Includes the subspace methods and the optional Nevergrad
#: large-scale methods.
LARGE_SCALE = frozenset(
    {"sep_cma_es", "lm_cma_es", "lm_ma_es", "sep_nes", "rm_es", "mmes", "vkd_cma_es"}
    | SUBSPACE
    | set(NEVERGRAD_METHODS)
)

#: Optimizers that need an optional third-party package.  ``optional_dependency``
#: returns the missing one (or None), so runners/tests can skip cleanly instead
#: of failing when it is absent.
OPTIONAL_OPTIMIZERS = frozenset({"bfgs", "pycma_es", "vkd_cma_es"} | set(NEVERGRAD_METHODS))


def optional_dependency(name: str) -> str | None:
    """The optional package ``name`` needs but that is not importable, or None."""
    if name in ("pycma_es", "vkd_cma_es"):
        module = "cma"
    elif name in NEVERGRAD_METHODS:
        module = "nevergrad"
    elif name == "bfgs":
        module = "scipy"
    else:
        module = None
    if module is None:
        return None
    try:
        __import__(module)
        return None
    except ImportError:
        return module


def get_optimizer(name: str) -> Solver:
    if name not in OPTIMIZERS:
        raise ValueError(f"Unknown optimizer {name!r}; choose from {sorted(OPTIMIZERS)}.")
    return OPTIMIZERS[name]


__all__ = [
    "DEFAULT_BENCHMARK_OPTIMIZERS",
    "GRADIENT_BASED",
    "LARGE_SCALE",
    "LOW_DIMENSIONAL",
    "NEVERGRAD_METHODS",
    "OPTIMIZERS",
    "OPTIONAL_OPTIMIZERS",
    "STOPS_EARLY",
    "SUBSPACE",
    "Solver",
    "adam",
    "bfgs",
    "block_coordinate_cma",
    "cma_es",
    "default_sigma0",
    "differential_evolution",
    "get_optimizer",
    "initial_point",
    "lm_cma_es",
    "lm_ma_es",
    "local_random_search",
    "make_nevergrad",
    "optional_dependency",
    "problem_bounds",
    "pso",
    "pycma_es",
    "random_search",
    "random_subspace_cma",
    "sep_cma_es",
    "separable_nes",
]
