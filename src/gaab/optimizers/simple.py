"""Baselines and population methods: random search, (1+1)-ES, PSO, DE, Adam, (L-)BFGS."""

from __future__ import annotations

import math

import numpy as np

from gaab.optimizers.base import (
    _BudgetedProblem,
    _finish,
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

    It spends one "evaluation" per step, so its curve shares the x-axis of the
    black-box methods -- but each of its steps also sees a gradient.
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


def _quasi_newton(method: str, problem, budget: int, rng, x0, kw) -> np.ndarray:
    """One scipy quasi-Newton trajectory; one evaluation is one loss-and-gradient call.

    When scipy stops (converged, or its line search fails) the Hessian memory is
    reset and it continues from the best point; it ends once that brings no
    progress, usually well before the budget is spent.
    """
    from scipy.optimize import minimize

    if not hasattr(problem, "objective"):
        raise TypeError(f"{method} needs a GrokkingProblem (it uses analytic gradients).")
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
    if method == "L-BFGS-B":
        options |= {"ftol": 0.0, "maxfun": budget}
    try:
        previous, x = np.inf, start
        while f.remaining > 0:
            with np.errstate(all="ignore"):
                minimize(value_and_grad, x, jac=True, method=method, options=options)
            if f.best_x is None or not f.best_y < previous * (1.0 - 1e-9):
                break
            previous, x = f.best_y, f.best_x
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, start)


def lbfgs(problem, budget: int, rng: np.random.Generator, x0=None, **kw) -> np.ndarray:
    """L-BFGS (scipy's L-BFGS-B, no bounds): gradient-based, limited memory."""
    return _quasi_newton("L-BFGS-B", problem, budget, rng, x0, kw)


def bfgs(problem, budget: int, rng: np.random.Generator, x0=None, **kw) -> np.ndarray:
    """BFGS (scipy): gradient-based, with the dense inverse Hessian."""
    return _quasi_newton("BFGS", problem, budget, rng, x0, kw)
