"""Limited-memory CMA variants (LM-MA-ES, LM-CMA-ES)."""

from __future__ import annotations

import math

import numpy as np

from gaab.optimizers.base import (
    _BudgetedProblem,
    _finish,
    default_sigma0,
    initial_point,
)
from gaab.optimizers.cma import _cma_weights


# ---------------------------------------------------------------------------
# large-scale variants
#
# Full CMA-ES stores and eigendecomposes an n x n covariance matrix, which is
# what makes it the wrong tool at the top of this suite's dimension range.  The
# two methods below keep a *limited memory* of m ~ 4 + 3 ln n direction vectors
# instead, so an iteration costs O(m n lambda) rather than O(n^2 lambda), and
# unlike `sep_cma_es` they can still learn non-separable structure -- which a
# neural-network landscape is full of.
# ---------------------------------------------------------------------------
def _memory_size(n: int) -> int:
    return int(4 + math.floor(3 * math.log(n)))


def lm_ma_es(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    sigma0: float | None = None,
    popsize: int | None = None,
    memory: int | None = None,
    **kw,
) -> np.ndarray:
    """LM-MA-ES (Loshchilov, Glasmachers & Beyer, 2019).

    Limited-memory matrix adaptation: the sampling transform is a product of
    ``m`` rank-one corrections built from the same weighted step ``wz`` at
    ``m`` different learning rates, so the memory spans several time scales at
    once.  No covariance matrix is ever formed.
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
    m = int(memory or _memory_size(n))

    c_sigma = min(1.0, 2.0 * lam / n)
    # Geometrically spaced learning rates: M[0] tracks the newest direction,
    # M[m-1] averages over the longest horizon.
    c_d = np.array([1.0 / (1.5**i * n) for i in range(m)])
    c_c = np.clip(np.array([lam / (4.0**i * n) for i in range(m)]), 0.0, 1.0)

    M = np.zeros((m, n))
    p_sigma = np.zeros(n)
    generation = 0

    try:
        while f.remaining > 0:
            Z = rng.standard_normal((lam, n))
            D = Z.copy()
            for i in range(min(generation, m)):
                # D <- (1 - c_d) D + c_d (D M_i^T) M_i, one rank-one correction
                # applied to the whole population at once.
                D = (1.0 - c_d[i]) * D + c_d[i] * np.outer(D @ M[i], M[i])

            fitness = f.batch(xmean + sigma * D)
            order = np.argsort(fitness)[:mu]

            wz = w @ Z[order]
            xmean = xmean + sigma * (w @ D[order])

            p_sigma = (1 - c_sigma) * p_sigma + math.sqrt(mueff * c_sigma * (2 - c_sigma)) * wz
            for i in range(m):
                M[i] = (1 - c_c[i]) * M[i] + math.sqrt(mueff * c_c[i] * (2 - c_c[i])) * wz

            sigma *= math.exp(0.5 * c_sigma * (float(p_sigma @ p_sigma) / n - 1.0))
            sigma = float(np.clip(sigma, 1e-16, 1e4))
            generation += 1
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, xmean)


class _CholeskyMemory:
    """The limited-memory Cholesky factor ``A`` that LM-CMA samples through.

    ``A`` is held as a product of rank-one factors ``F_t = a I + beta_t v v^T``
    (``a = sqrt(1 - c_1)``), one per remembered search direction.  Choosing
    ``beta_t`` so that ``F_t F_t^T`` contributes exactly ``c_1 p p^T`` makes the
    product reproduce the rank-one covariance update ``C <- (1 - c_1) C +
    c_1 p p^T`` -- without ever storing ``C``.  Both ``A z`` and ``A^-1 x`` are
    then O(m n).
    """

    def __init__(self, n: int, memory: int, c_1: float) -> None:
        self.n = n
        self.memory = memory
        self.c_1 = c_1
        self.a = math.sqrt(1.0 - c_1)
        self.vectors: list[np.ndarray] = []
        self.beta: list[float] = []
        self.saved_at: list[int] = []

    def transform(self, z: np.ndarray) -> np.ndarray:
        """``A z``: apply the newest factor first, the oldest last."""
        x = z
        for v, b in zip(reversed(self.vectors), reversed(self.beta)):
            x = self.a * x + b * (x @ v) * v
        return x

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        """``A^-1 x`` via Sherman-Morrison on each factor, oldest first."""
        z = x
        inv_a = 1.0 / self.a
        for v, b in zip(self.vectors, self.beta):
            delta = b / (self.a * (self.a + b * float(v @ v)))
            z = inv_a * z - delta * (z @ v) * v
        return z

    def _evict(self, n_steps: int) -> int:
        """Which slot to overwrite, keeping the remembered times well spread.

        Directions saved a similar number of iterations apart are largely
        redundant, so the pair with the smallest temporal gap loses its older
        member; if every gap is already wide, the oldest goes.
        """
        gaps = np.diff(self.saved_at)
        if len(gaps) and gaps.min() < n_steps:
            return int(np.argmin(gaps))
        return 0

    def update(self, p_c: np.ndarray, generation: int, n_steps: int) -> None:
        v = self.inverse_transform(p_c)
        norm2 = float(v @ v)
        if not np.isfinite(norm2) or norm2 <= 1e-300:
            return
        beta = (self.a / norm2) * (math.sqrt(1.0 + self.c_1 * norm2 / (1.0 - self.c_1)) - 1.0)
        if not np.isfinite(beta):
            return

        if len(self.vectors) < self.memory:
            slot = len(self.vectors)
            self.vectors.append(v)
            self.beta.append(beta)
            self.saved_at.append(generation)
            return

        slot = self._evict(n_steps)
        del self.vectors[slot], self.beta[slot], self.saved_at[slot]
        self.vectors.append(v)
        self.beta.append(beta)
        self.saved_at.append(generation)


def lm_cma_es(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    sigma0: float | None = None,
    popsize: int | None = None,
    memory: int | None = None,
    n_steps: int | None = None,
    **kw,
) -> np.ndarray:
    """LM-CMA-ES (Loshchilov, 2015) with the population success rule.

    Keeps ``m`` past evolution-path snapshots as the factors of a limited-memory
    Cholesky factor (:class:`_CholeskyMemory`), and adapts the step size by
    comparing the current population's fitness ranks against the previous one --
    no conjugate evolution path, which is what would need the full ``C``.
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
    m = int(memory or _memory_size(n))
    steps = int(n_steps if n_steps is not None else max(1, n // m))

    c_c = 0.5 / math.sqrt(n)
    c_1 = 1.0 / (10.0 * math.log(n + 1.0))
    # Population success rule: c_sigma smooths the rank comparison, z_target is
    # the success level the step size is driven towards.
    c_sigma, d_sigma, z_target = 0.3, 1.0, 0.25

    memory_A = _CholeskyMemory(n, m, c_1)
    p_c = np.zeros(n)
    s = 0.0
    previous: np.ndarray | None = None
    generation = 0

    try:
        while f.remaining > 0:
            Z = rng.standard_normal((lam, n))
            D = np.array([memory_A.transform(z) for z in Z])
            fitness = f.batch(xmean + sigma * D)

            order = np.argsort(fitness)
            step = w @ D[order[:mu]]
            xmean = xmean + sigma * step

            p_c = (1 - c_c) * p_c + math.sqrt(c_c * (2 - c_c) * mueff) * step
            if generation % steps == 0:
                memory_A.update(p_c, generation, steps)

            if previous is not None:
                # Rank the two populations jointly; a positive mean rank shift
                # means the new population is winning, so the step grows.
                joint = np.concatenate([fitness, previous])
                ranks = np.empty(len(joint))
                ranks[np.argsort(joint)] = np.arange(len(joint))
                shift = float(np.sum(ranks[lam:] - ranks[:lam])) / (lam * lam)
                s = (1 - c_sigma) * s + c_sigma * (shift - z_target)
                sigma *= math.exp(s / d_sigma)
                sigma = float(np.clip(sigma, 1e-16, 1e4))
            previous = fitness
            generation += 1
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, xmean)
