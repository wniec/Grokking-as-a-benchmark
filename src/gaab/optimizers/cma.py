"""Full-covariance and separable CMA-ES, plus the plain-callable CMA core."""

from __future__ import annotations

import math

import numpy as np

from gaab.optimizers.base import (
    _BudgetedProblem,
    _finish,
    default_sigma0,
    initial_point,
)


def _cma_weights(n: int, lam: int) -> tuple[int, np.ndarray, float]:
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1.0 / np.sum(w**2)
    return mu, w, float(mueff)


def cma_es(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    sigma0: float | None = None,
    popsize: int | None = None,
    **kw,
) -> np.ndarray:
    """(mu/mu_w, lambda)-CMA-ES with full covariance adaptation.

    A textbook implementation (Hansen, 2016) rather than a wrapper, so the
    benchmark has no optional dependency; ``pycma_es`` below defers to the
    reference ``cma`` package when it is installed.
    """
    f = _BudgetedProblem(problem, budget)
    n = problem.meta_data.n_variables
    xmean = (
        initial_point(problem, rng, kw.get("x0_mode", "init"))
        if x0 is None
        else np.asarray(x0, float).copy()
    )
    sigma = float(sigma0 if sigma0 is not None else default_sigma0(xmean))

    lam = int(popsize or 4 + math.floor(3 * math.log(n)))
    mu, w, mueff = _cma_weights(n, lam)

    cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n)
    cs = (mueff + 2.0) / (n + mueff + 5.0)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs
    chiN = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

    pc = np.zeros(n)
    ps = np.zeros(n)
    B = np.eye(n)
    D = np.ones(n)
    C = np.eye(n)
    invsqrtC = np.eye(n)
    eigeneval = 0
    counteval = 0

    try:
        while f.remaining > 0:
            z = rng.standard_normal((lam, n))
            y = (z * D) @ B.T
            xs = xmean + sigma * y
            fitness = f.batch(xs)
            counteval += lam

            order = np.argsort(fitness)
            y_sel = y[order[:mu]]
            y_w = w @ y_sel
            xmean = xmean + sigma * y_w

            ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (invsqrtC @ y_w)
            hsig = float(
                np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * counteval / lam))
                < (1.4 + 2.0 / (n + 1)) * chiN
            )
            pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * y_w

            rank_one = np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C
            rank_mu = (y_sel * w[:, None]).T @ y_sel
            C = (1 - c1 - cmu) * C + c1 * rank_one + cmu * rank_mu

            sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1.0))
            sigma = float(np.clip(sigma, 1e-16, 1e4))

            # Eigen-decomposition is O(n^3); amortize it as Hansen prescribes.
            if counteval - eigeneval > lam / (c1 + cmu) / n / 10.0:
                eigeneval = counteval
                C = np.triu(C) + np.triu(C, 1).T
                eigvals, B = np.linalg.eigh(C)
                eigvals = np.maximum(eigvals, 1e-20)
                D = np.sqrt(eigvals)
                invsqrtC = (B / D) @ B.T
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, xmean)


def sep_cma_es(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    sigma0: float | None = None,
    popsize: int | None = None,
    **kw,
) -> np.ndarray:
    """Separable CMA-ES (diagonal covariance): O(n) per sample.

    The right baseline at the top of this suite's dimension range, where full
    covariance adaptation cannot pay for itself within a realistic budget.
    """
    f = _BudgetedProblem(problem, budget)
    n = problem.meta_data.n_variables
    xmean = (
        initial_point(problem, rng, kw.get("x0_mode", "init"))
        if x0 is None
        else np.asarray(x0, float).copy()
    )
    sigma = float(sigma0 if sigma0 is not None else default_sigma0(xmean))

    lam = int(popsize or 4 + math.floor(3 * math.log(n)))
    mu, w, mueff = _cma_weights(n, lam)

    cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n)
    cs = (mueff + 2.0) / (n + mueff + 5.0)
    # Sep-CMA-ES speeds the learning rates up by (n + 2) / 3 (Ros & Hansen, 2008).
    boost = (n + 2.0) / 3.0
    c1 = min(1.0, boost * 2.0 / ((n + 1.3) ** 2 + mueff))
    cmu = min(
        1.0 - c1,
        boost * 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) ** 2 + mueff),
    )
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs
    chiN = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

    pc = np.zeros(n)
    ps = np.zeros(n)
    d = np.ones(n)  # diagonal standard deviations
    counteval = 0

    try:
        while f.remaining > 0:
            z = rng.standard_normal((lam, n))
            y = z * d
            fitness = f.batch(xmean + sigma * y)
            counteval += lam

            order = np.argsort(fitness)
            y_sel = y[order[:mu]]
            y_w = w @ y_sel
            xmean = xmean + sigma * y_w

            ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (y_w / d)
            hsig = float(
                np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * counteval / lam))
                < (1.4 + 2.0 / (n + 1)) * chiN
            )
            pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * y_w

            c_diag = d**2
            c_diag = (
                (1 - c1 - cmu) * c_diag
                + c1 * (pc**2 + (1 - hsig) * cc * (2 - cc) * c_diag)
                + cmu * (w @ (y_sel**2))
            )
            d = np.sqrt(np.maximum(c_diag, 1e-20))

            sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1.0))
            sigma = float(np.clip(sigma, 1e-16, 1e4))
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, xmean)


def _cma_core(evaluate, mean, sigma, rng, max_evals, popsize=None) -> np.ndarray:
    """(mu/mu_w, lambda)-CMA-ES minimizing a plain callable over R^n.

    Decoupled from the IOH problem interface: ``evaluate(x) -> float`` is called
    directly (it may raise ``_BudgetedProblem.Exhausted`` to stop everything, in
    which case this propagates and the outer solver finalizes from the global
    best).  Returns the best point this core evaluated; stops after whole
    generations fill ``max_evals``.
    """
    mean = np.asarray(mean, dtype=np.float64).copy()
    n = mean.size
    best_x, best_f = mean.copy(), np.inf
    if n == 0 or max_evals < 1:
        return best_x
    sigma = float(sigma)
    lam = int(popsize or 4 + math.floor(3 * math.log(max(n, 2))))
    lam = max(lam, 4)
    mu, w, mueff = _cma_weights(n, lam)

    cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n)
    cs = (mueff + 2.0) / (n + mueff + 5.0)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) ** 2 + mueff))
    damps = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + cs
    chiN = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

    pc = np.zeros(n)
    ps = np.zeros(n)
    B = np.eye(n)
    D = np.ones(n)
    C = np.eye(n)
    invsqrtC = np.eye(n)
    eigeneval = counteval = used = 0

    while used + lam <= max_evals:
        z = rng.standard_normal((lam, n))
        y = (z * D) @ B.T
        xs = mean + sigma * y
        fitness = np.array([float(evaluate(x)) for x in xs])
        used += lam
        counteval += lam

        j = int(np.argmin(fitness))
        if fitness[j] < best_f:
            best_f, best_x = float(fitness[j]), xs[j].copy()

        order = np.argsort(fitness)
        y_sel = y[order[:mu]]
        y_w = w @ y_sel
        mean = mean + sigma * y_w
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (invsqrtC @ y_w)
        hsig = float(
            np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * counteval / lam))
            < (1.4 + 2.0 / (n + 1)) * chiN
        )
        pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * y_w
        rank_one = np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C
        rank_mu = (y_sel * w[:, None]).T @ y_sel
        C = (1 - c1 - cmu) * C + c1 * rank_one + cmu * rank_mu
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1.0))
        sigma = float(np.clip(sigma, 1e-16, 1e4))
        if counteval - eigeneval > lam / (c1 + cmu) / n / 10.0:
            eigeneval = counteval
            C = np.triu(C) + np.triu(C, 1).T
            eigvals, B = np.linalg.eigh(C)
            eigvals = np.maximum(eigvals, 1e-20)
            D = np.sqrt(eigvals)
            invsqrtC = (B / D) @ B.T
    return best_x
