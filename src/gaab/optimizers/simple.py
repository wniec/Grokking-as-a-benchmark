"""Baselines and population methods: random search, (1+1)-ES, PSO, DE, NES, Adam."""

from __future__ import annotations

import math

import numpy as np

from gaab.optimizers.base import (
    _BudgetedProblem,
    _finish,
    default_sigma0,
    initial_point,
)


def random_search(problem, budget: int, rng: np.random.Generator, x0=None, **kw) -> np.ndarray:
    """Independent draws from the region of interest (the box, or the init
    distribution for an unconstrained problem).  The floor every other method must beat."""
    f = _BudgetedProblem(problem, budget)
    x0 = initial_point(problem, rng, kw.get("x0_mode", "init")) if x0 is None else np.asarray(x0)
    try:
        f(x0)
        while f.remaining > 0:
            f(f.sample_region(rng))
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, x0)


#: 1/5th-success rule: multiply sigma by ``c`` after a success and by
#: ``c ** -0.25`` after a failure, which settles at a 20% success rate.
_STEP_UP = 1.5**0.25
_STEP_DOWN = _STEP_UP**-0.25


def local_random_search(
    problem, budget: int, rng: np.random.Generator, x0=None, sigma0: float = 0.1, **kw
) -> np.ndarray:
    """(1+1) Gaussian hill climber with a 1/5th-success step-size rule."""
    f = _BudgetedProblem(problem, budget)
    n = problem.meta_data.n_variables
    x = (
        initial_point(problem, rng, kw.get("x0_mode", "init"))
        if x0 is None
        else np.asarray(x0, float)
    )
    sigma = float(sigma0)
    try:
        y = f(x)
        while f.remaining > 0:
            cand = x + sigma * rng.normal(size=n)
            y_cand = f(cand)
            if y_cand <= y:
                x, y, sigma = cand, y_cand, sigma * _STEP_UP
            else:
                sigma *= _STEP_DOWN
            sigma = float(np.clip(sigma, 1e-12, 1e2))
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, x)


def pso(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    swarm_size: int | None = None,
    inertia: float = 0.729,
    cognitive: float = 1.49445,
    social: float = 1.49445,
    **kw,
) -> np.ndarray:
    """Standard constriction-coefficient particle swarm optimization."""
    f = _BudgetedProblem(problem, budget)
    n = problem.meta_data.n_variables
    swarm = int(swarm_size or min(40, 10 + 2 * int(math.sqrt(n))))
    span = f.span  # the box, or +-3 sd of the init when unconstrained

    centre = (
        initial_point(problem, rng, kw.get("x0_mode", "init"))
        if x0 is None
        else np.asarray(x0, float)
    )
    # Seed the swarm around a valid network initialization rather than
    # uniformly in the box, for the reason given in `initial_point`.
    scale = 0.5 * float(np.mean(np.abs(centre))) + 1e-3
    x = centre + rng.normal(0.0, scale, size=(swarm, n))
    x[0] = centre
    x = np.clip(x, f.lb, f.ub)
    v = rng.uniform(-0.1, 0.1, size=(swarm, n)) * span

    try:
        p_best = x.copy()
        p_val = f.batch(x)
        g_idx = int(np.argmin(p_val))
        g_best, g_val = p_best[g_idx].copy(), float(p_val[g_idx])

        while f.remaining > 0:
            r1 = rng.random((swarm, n))
            r2 = rng.random((swarm, n))
            v = inertia * v + cognitive * r1 * (p_best - x) + social * r2 * (g_best - x)
            v = np.clip(v, -0.5 * span, 0.5 * span)
            x = np.clip(x + v, f.lb, f.ub)

            vals = f.batch(x)
            improved = vals < p_val
            p_best[improved] = x[improved]
            p_val[improved] = vals[improved]
            g_idx = int(np.argmin(p_val))
            if p_val[g_idx] < g_val:
                g_best, g_val = p_best[g_idx].copy(), float(p_val[g_idx])
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, centre)


def differential_evolution(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    pop_size: int | None = None,
    F: float = 0.5,
    CR: float = 0.9,
    **kw,
) -> np.ndarray:
    """DE/rand/1/bin."""
    f = _BudgetedProblem(problem, budget)
    n = problem.meta_data.n_variables
    npop = int(pop_size or min(50, 10 + 2 * int(math.sqrt(n))))

    centre = (
        initial_point(problem, rng, kw.get("x0_mode", "init"))
        if x0 is None
        else np.asarray(x0, float)
    )
    scale = 0.5 * float(np.mean(np.abs(centre))) + 1e-3
    pop = np.clip(centre + rng.normal(0.0, scale, size=(npop, n)), f.lb, f.ub)
    pop[0] = centre

    try:
        vals = f.batch(pop)
        while f.remaining > 0:
            for i in range(npop):
                idxs = rng.choice(npop, 3, replace=False)
                while i in idxs:
                    idxs = rng.choice(npop, 3, replace=False)
                a, b, c = pop[idxs]
                mutant = np.clip(a + F * (b - c), f.lb, f.ub)
                cross = rng.random(n) < CR
                cross[rng.integers(n)] = True
                trial = np.where(cross, mutant, pop[i])
                y = f(trial)
                if y <= vals[i]:
                    pop[i], vals[i] = trial, y
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, centre)


def adam(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    **kw,
) -> np.ndarray:
    """Gradient-based reference. NOT a black-box method -- reported separately.

    It spends one "evaluation" per step so its curve is directly comparable on
    the same x-axis, and it is the ceiling the black-box methods are measured
    against: on these landscapes it is the only method that reliably groks.
    """
    if not hasattr(problem, "objective"):
        raise TypeError("adam needs a GrokkingProblem (it uses analytic gradients).")
    f = _BudgetedProblem(problem, budget)
    x = (
        initial_point(problem, rng, kw.get("x0_mode", "init"))
        if x0 is None
        else np.asarray(x0, float).copy()
    )
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    try:
        for step in range(1, budget + 1):
            f(x)  # keeps IOH's counter and the improvement history honest
            _, g = problem.objective.loss_and_grad(x)
            if not np.all(np.isfinite(g)):
                break
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g * g
            x = x - lr * (m / (1 - beta1**step)) / (np.sqrt(v / (1 - beta2**step)) + eps)
            x = np.clip(x, f.lb, f.ub)
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, x)


def bfgs(problem, budget: int, rng: np.random.Generator, x0=None, **kw) -> np.ndarray:
    """Dense BFGS (scipy): the full n x n inverse Hessian, no limited memory.

    Gradient-based, like ``adam``: one evaluation is one loss-and-gradient call.
    A single trajectory from ``x0``.  When scipy stops (converged, or its line
    search fails) the Hessian is reset and it continues from the best point; it
    ends once that brings no progress, usually well before the budget is spent.
    """
    try:
        from scipy.optimize import minimize
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("bfgs requires the optional `scipy` package.") from exc

    if not hasattr(problem, "objective"):
        raise TypeError("bfgs needs a GrokkingProblem (it uses analytic gradients).")
    f = _BudgetedProblem(problem, budget)
    start = (
        initial_point(problem, rng, kw.get("x0_mode", "init"))
        if x0 is None
        else np.asarray(x0, float).copy()
    )

    def value_and_grad(x):
        y = f(x)
        _, g = problem.objective.loss_and_grad(x)
        return y, np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)

    options = {"gtol": 1e-12, "maxiter": budget}
    try:
        previous, x = np.inf, start
        while f.remaining > 0:
            with np.errstate(all="ignore"):
                minimize(value_and_grad, x, jac=True, method="BFGS", options=options)
            if f.best_x is None or not f.best_y < previous * (1.0 - 1e-9):
                break
            previous, x = f.best_y, f.best_x
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, start)


def separable_nes(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    sigma0: float | None = None,
    popsize: int | None = None,
    **kw,
) -> np.ndarray:
    """Separable Natural Evolution Strategy (Wierstra et al., 2014).

    A different family from CMA/MA-ES: it follows the *natural gradient* of the
    expected fitness under a Gaussian with a per-coordinate standard deviation.
    The separable (diagonal) parameterization makes every step O(n), so like
    ``sep_cma_es`` it is a large-scale method -- but it cannot represent
    correlations, which is exactly the axis this benchmark's rugged landscapes
    probe.
    """
    f = _BudgetedProblem(problem, budget)
    n = problem.meta_data.n_variables
    mean = (
        initial_point(problem, rng, kw.get("x0_mode", "init"))
        if x0 is None
        else np.asarray(x0, float).copy()
    )
    sigma = float(sigma0 if sigma0 is not None else default_sigma0(mean)) * np.ones(n)

    lam = int(popsize or 4 + math.floor(3 * math.log(n)))
    eta_mean = 1.0
    eta_sigma = (3.0 + math.log(n)) / (5.0 * math.sqrt(n))

    # Fitness shaping: rank-based utilities that sum to zero (Wierstra 2014).
    ranks = np.arange(1, lam + 1)
    raw = np.maximum(0.0, math.log(lam / 2.0 + 1.0) - np.log(ranks))
    utilities = raw / raw.sum() - 1.0 / lam

    try:
        while f.remaining > 0:
            noise = rng.standard_normal((lam, n))
            fitness = f.batch(mean + sigma * noise)

            util = np.empty(lam)
            util[np.argsort(fitness)] = utilities  # best-ranked gets highest utility

            grad_mean = util @ noise
            grad_sigma = util @ (noise * noise - 1.0)
            mean = mean + eta_mean * sigma * grad_mean
            sigma = sigma * np.exp(0.5 * eta_sigma * grad_sigma)
            sigma = np.clip(sigma, 1e-16, 1e4)
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, mean)
