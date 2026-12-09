"""Shared plumbing for the solvers: bounds, start points, budget accounting."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Solver = Callable[..., np.ndarray]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def problem_bounds(problem) -> tuple[np.ndarray, np.ndarray]:
    lb = np.asarray(problem.bounds.lb, dtype=np.float64)
    ub = np.asarray(problem.bounds.ub, dtype=np.float64)
    return lb, ub


def initial_point(problem, rng: np.random.Generator, mode: str = "init") -> np.ndarray:
    """Where to start.

    ``init`` uses the network's own fan-in-scaled initialization, which is the
    honest starting point for a neural-network landscape: a uniform draw from
    the box starts every run at an absurd weight scale and measures rescaling
    ability rather than optimization.
    """
    lb, ub = problem_bounds(problem)
    n = problem.meta_data.n_variables
    if mode == "init" and hasattr(problem, "initial_theta"):
        return np.clip(problem.initial_theta(seed=int(rng.integers(1 << 30))), lb, ub)
    if mode == "zeros":
        return np.zeros(n)
    return rng.uniform(lb, ub, size=n)


def default_sigma0(x0: np.ndarray) -> float:
    """Initial step size for a step-size-adaptive method.

    The usual "a quarter of the domain width" rule is badly wrong here: the box
    is [-2, 2] but a network initialization has an RMS weight around 0.2, so a
    quarter-width step scatters every offspring into a region where the loss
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
        self.lb, self.ub = problem_bounds(problem)

    @property
    def remaining(self) -> int:
        return self.budget - self.used

    def __call__(self, x: np.ndarray) -> float:
        if self.used >= self.budget:
            raise self.Exhausted
        x = np.clip(np.asarray(x, dtype=np.float64), self.lb, self.ub)
        y = float(self.problem(x.tolist()))
        self.used += 1
        if y < self.best_y:
            self.best_y, self.best_x = y, x.copy()
        return y

    def batch(self, xs: np.ndarray) -> np.ndarray:
        return np.array([self(x) for x in xs])


def _finish(budgeted: _BudgetedProblem, fallback: np.ndarray) -> np.ndarray:
    return budgeted.best_x if budgeted.best_x is not None else fallback
