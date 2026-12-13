"""Shared plumbing for the solvers: bounds, start points, budget accounting.

**Bounded vs unconstrained.**  A problem with ``unconstrained = True`` (every
GaaB problem) is searched without a box: :class:`_BudgetedProblem` exposes
``lb = -inf`` / ``ub = +inf``, so every ``np.clip(x, f.lb, f.ub)`` in a solver is
a no-op, and nothing is clipped.  Where a solver needs a *region* -- to sample
(random search), or a scale (PSO velocities) -- it uses the problem's region of
interest instead: the initialization distribution ``N(0, diag(init_std**2))``.
Bounded problems (BBOB, for validating the solvers) keep their box.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Solver = Callable[..., np.ndarray]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def problem_bounds(problem) -> tuple[np.ndarray, np.ndarray]:
    """The box a solver must respect: ``(-inf, inf)`` for an unconstrained problem."""
    lb = np.asarray(problem.bounds.lb, dtype=np.float64)
    ub = np.asarray(problem.bounds.ub, dtype=np.float64)
    if is_unconstrained(problem):
        return np.full_like(lb, -np.inf), np.full_like(ub, np.inf)
    return lb, ub


def is_unconstrained(problem) -> bool:
    return bool(getattr(problem, "unconstrained", False))


def region_std(problem) -> np.ndarray:
    """Per-coordinate spread of the region of interest.

    Unconstrained: the initialization std.  Bounded: the std of a uniform draw
    from the box, ``(ub - lb) / sqrt(12)``.
    """
    if is_unconstrained(problem):
        return np.asarray(problem.init_std(), dtype=np.float64)
    lb, ub = problem_bounds(problem)
    return (ub - lb) / np.sqrt(12.0)


def sample_region(problem, rng: np.random.Generator) -> np.ndarray:
    """One draw from the region of interest (init distribution, or uniform in the box)."""
    if is_unconstrained(problem):
        return np.asarray(problem.init_std(), dtype=np.float64) * rng.standard_normal(
            problem.meta_data.n_variables
        )
    lb, ub = problem_bounds(problem)
    return rng.uniform(lb, ub)


def initial_point(problem, rng: np.random.Generator, mode: str = "init") -> np.ndarray:
    """Where to start.

    ``init`` uses the network's own fan-in-scaled initialization, which is the
    honest starting point for a neural-network landscape.  ``uniform`` (any
    other mode) is a draw from the region of interest: the box for a bounded
    problem, the initialization distribution for an unconstrained one.
    """
    lb, ub = problem_bounds(problem)
    n = problem.meta_data.n_variables
    if mode == "init" and hasattr(problem, "initial_theta"):
        return np.clip(problem.initial_theta(seed=int(rng.integers(1 << 30))), lb, ub)
    if mode == "zeros":
        return np.zeros(n)
    return sample_region(problem, rng)


def default_sigma0(x0: np.ndarray) -> float:
    """Initial step size for a step-size-adaptive method.

    The usual "a quarter of the domain width" rule is badly wrong here: there is
    no domain, and a network initialization has an RMS weight around 0.2, so a
    large step scatters every offspring into a region where the loss
    carries no signal and the whole budget goes on shrinking sigma back down.
    Scaling to the RMS of the starting point puts the first population inside
    the basin the initialization already sits in.
    """
    rms = float(np.sqrt(np.mean(np.asarray(x0, dtype=np.float64) ** 2)))
    return max(0.3 * rms, 1e-3)


class _BudgetedProblem:
    """Counts evaluations and stops the solver once the budget is spent."""

    class Exhausted(Exception):
        pass

    def __init__(self, problem, budget: int) -> None:
        self.problem = problem
        self.budget = int(budget)
        self.used = 0
        self.best_x: np.ndarray | None = None
        self.best_y = np.inf
        self.unconstrained = is_unconstrained(problem)
        self.lb, self.ub = problem_bounds(problem)  # +-inf when unconstrained
        self.region_std = region_std(problem)

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def __call__(self, x: np.ndarray) -> float:
        if self.used >= self.budget:
            raise self.Exhausted
        x = np.asarray(x, dtype=np.float64)
        if not self.unconstrained:
            x = np.clip(x, self.lb, self.ub)
        y = float(self.problem(x.tolist()))
        self.used += 1
        if y < self.best_y:
            self.best_y, self.best_x = y, x.copy()
        return y

    def sample_region(self, rng: np.random.Generator) -> np.ndarray:
        """A draw from the region of interest (see :func:`sample_region`)."""
        return sample_region(self.problem, rng)

    @property
    def span(self) -> np.ndarray:
        """Per-coordinate width of the search region: the box, or +-3 sd of the init."""
        return self.ub - self.lb if not self.unconstrained else 6.0 * self.region_std

    def batch(self, xs: np.ndarray) -> np.ndarray:
        return np.array([self(x) for x in xs])


def _finish(budgeted: _BudgetedProblem, fallback: np.ndarray) -> np.ndarray:
    return budgeted.best_x if budgeted.best_x is not None else fallback
