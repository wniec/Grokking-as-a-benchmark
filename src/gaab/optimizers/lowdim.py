"""Optimizers that exploit low-dimensional structure in the search.

The landscape analysis found that Adam's route to a grokking solution lies in
~2--3 principal directions out of 72--199 parameters, while a *fixed* random
subspace has to be large (d=30 fails, d=129 groks) before it contains a solution
at all.  The methods here test that dichotomy from the black-box side:

* **learned subspaces** -- adapted online from the search itself:
  ``guided_es`` (the span of recent mean steps), ``pca_cma_es`` (PCA of the
  best evaluated points), ``rm_es`` / ``mmes`` (a low-rank covariance built
  from a few evolution paths), and ``vkd_cma_es`` (restricted covariance with an
  adapted rank, via pycma);
* **fixed random subspaces** -- ``remeda`` (one embedding), ``x_rego`` (a fresh
  embedding anchored at the incumbent, repeatedly) and ``baxus`` (a nested
  count-sketch embedding that grows when progress stalls);
* **baselines from the neighbouring literatures** -- ``openai_es`` (the
  neuroevolution workhorse) and ``turbo`` (trust-region Bayesian optimization).

Every solver keeps the signature of :mod:`gaab.optimizers`
(``solver(problem, budget, rng, x0=None, **kw) -> best x``) and only calls the
problem, so the benchmark's evaluation counting and box clipping apply
unchanged.  Several of them are *compositions*: they run an existing solver
from :mod:`gaab.optimizers` inside a subspace through :class:`_View`.

Implementation notes that matter when reading results:

* ``rm_es`` and ``mmes`` follow the sampling and step-size schemes of Li &
  Zhang (2018) and He et al. (2021) but are compact re-implementations; their
  constants are documented defaults, not tuned values from the papers.
* ``turbo`` and ``baxus`` use an isotropic Matern-5/2 Gaussian process whose
  length scale is chosen by marginal likelihood on a grid, a cubic trust region
  and independent (per-candidate) Thompson draws.  That keeps them NumPy-only
  and affordable at this suite's 60k-evaluation budget, at the price of being
  lighter than the reference implementations.
"""

from __future__ import annotations

import math
from collections import deque
from types import SimpleNamespace

import numpy as np

from gaab.optimizers.base import _BudgetedProblem, _finish, default_sigma0, initial_point
from gaab.optimizers.cma import _cma_weights, cma_es
from gaab.optimizers.limited_memory import lm_ma_es

#: Bounds handed to solvers that run inside a subspace.  The subspace has no box
#: of its own -- the outer `_BudgetedProblem` clips every lifted point into the
#: real one when the problem is bounded -- so the inner solver must not clip.
_OPEN = 1e12


def _start(problem, rng, x0, kw) -> np.ndarray:
    return (
        initial_point(problem, rng, kw.get("x0_mode", "init"))
        if x0 is None
        else np.asarray(x0, float).copy()
    )


class _View:
    """The problem seen through ``x = anchor + basis @ z`` (or unchanged).

    Duck-types the few attributes the solvers in :mod:`gaab.optimizers` read
    (``meta_data.n_variables``, ``bounds``, ``__call__``), so any of them can
    search a subspace.  Evaluations go through the *outer* budget, so an inner
    solver stops as soon as the whole run is out of evaluations: the outer
    ``Exhausted`` is the same exception class the inner solver already catches.
    """

    def __init__(self, outer: _BudgetedProblem, anchor=None, basis=None) -> None:
        self.outer = outer
        self.anchor = anchor
        self.basis = basis
        if basis is None:
            d = outer.lb.size
            lb, ub = outer.lb, outer.ub
        else:
            d = basis.shape[1]
            lb, ub = np.full(d, -_OPEN), np.full(d, _OPEN)
        self.meta_data = SimpleNamespace(n_variables=d)
        self.bounds = SimpleNamespace(lb=lb, ub=ub)
        # The full view is the problem itself: same region of interest.  A
        # subspace view is unbounded (``_OPEN``) and has no init of its own.
        self.unconstrained = outer.unconstrained if basis is None else False
        self._region_std = outer.region_std if basis is None else None

    def init_std(self) -> np.ndarray:
        return self._region_std

    def lift(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        return z if self.basis is None else self.anchor + self.basis @ z

    def __call__(self, z) -> float:
        return self.outer(self.lift(z))


class _Recording(_BudgetedProblem):
    """A budget that also keeps the evaluated points (for PCA)."""

    def __init__(self, problem, budget: int, keep: int) -> None:
        super().__init__(problem, budget)
        self.xs: deque = deque(maxlen=keep)
        self.ys: deque = deque(maxlen=keep)

    def __call__(self, x) -> float:
        y = super().__call__(x)
        x = np.asarray(x, dtype=np.float64)
        self.xs.append(x if self.unconstrained else np.clip(x, self.lb, self.ub))
        self.ys.append(y)
        return y


def _run_inner(solver, view: _View, budget: int, rng, x0, **kw) -> None:
    """Run ``solver`` on ``view`` for at most ``budget`` of the outer budget."""
    budget = min(int(budget), view.outer.remaining)
    if budget > 0:
        solver(view, budget, rng, x0=x0, **kw)


def _centered_ranks(values: np.ndarray) -> np.ndarray:
    """Fitness shaping for minimization: best -> +0.5, worst -> -0.5."""
    ranks = np.empty(values.size)
    ranks[np.argsort(values)] = np.arange(values.size)
    return 0.5 - ranks / max(values.size - 1, 1)


# ---------------------------------------------------------------------------
# antithetic ES: OpenAI-ES and Guided ES
# ---------------------------------------------------------------------------
def _antithetic_es(
    problem, budget, rng, x0, sigma0, popsize, lr, guide_k, alpha, use_adam, kw
) -> np.ndarray:
    f = _BudgetedProblem(problem, budget)
    n = problem.meta_data.n_variables
    x = _start(problem, rng, x0, kw)
    sigma = float(sigma0 if sigma0 is not None else default_sigma0(x))
    pairs = max(2, int(popsize or 4 + math.floor(3 * math.log(n))) // 2)
    step = float(lr if lr is not None else (0.5 if use_adam else 3.0) * sigma)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m = np.zeros(n)
    v = np.zeros(n)
    history: deque = deque(maxlen=max(int(guide_k), 1))

    try:
        f(x)
        t = 0
        while f.remaining > 0:
            iso = rng.standard_normal((pairs, n))
            if guide_k and len(history) > 0:
                # Orthonormal basis of the recent mean steps -- the black-box
                # analogue of the low-dimensional descent trajectory.
                U, _ = np.linalg.qr(np.array(history).T)
                k = U.shape[1]
                guided = rng.standard_normal((pairs, k)) @ U.T
                # Per-coordinate scale stays ~sigma: the isotropic part carries
                # a fraction alpha of the variance, the subspace the rest.
                eps_dir = math.sqrt(alpha) * iso + math.sqrt((1 - alpha) * n / k) * guided
            else:
                eps_dir = iso
            plus = f.batch(x + sigma * eps_dir)
            minus = f.batch(x - sigma * eps_dir)
            util = _centered_ranks(np.concatenate([plus, minus]))
            # Antithetic estimate of the *descent* direction (utilities already
            # reward low values, so this points downhill).
            g = (util[:pairs] - util[pairs:]) @ eps_dir / (2 * pairs)

            if use_adam:
                t += 1
                m = beta1 * m + (1 - beta1) * g
                v = beta2 * v + (1 - beta2) * g * g
                delta = step * (m / (1 - beta1**t)) / (np.sqrt(v / (1 - beta2**t)) + eps)
            else:
                delta = step * g
            x = np.clip(x + delta, f.lb, f.ub)
            if guide_k and np.any(g):
                # Guide with the gradient *estimates*, not the steps: an Adam
                # step is rescaled per coordinate, which inflates the pure-noise
                # coordinates and makes its direction useless as a guide.
                history.append(g / np.linalg.norm(g))
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, x)


def openai_es(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    sigma0: float | None = None,
    popsize: int | None = None,
    lr: float | None = None,
    **kw,
) -> np.ndarray:
    """OpenAI-ES (Salimans et al., 2017): antithetic ES + Adam, fixed sigma.

    The neuroevolution baseline ML reviewers expect: isotropic Gaussian
    perturbations, centered-rank fitness shaping, and Adam on the resulting
    gradient estimate.  It sits between ``sep_nes`` (no momentum, adapted
    sigma) and the gradient reference ``adam``.
    """
    return _antithetic_es(
        problem,
        budget,
        rng,
        x0,
        sigma0,
        popsize,
        lr,
        guide_k=0,
        alpha=1.0,
        use_adam=True,
        kw=kw,
    )


def guided_es(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    sigma0: float | None = None,
    popsize: int | None = None,
    lr: float | None = None,
    guide_k: int = 3,
    alpha: float = 0.5,
    **kw,
) -> np.ndarray:
    """Guided ES (Maheswaranathan et al., 2019) with self-guidance.

    Perturbations are drawn from ``alpha * I + (1 - alpha) * U U^T`` where
    ``U`` spans the last ``guide_k`` gradient estimates -- the search's own
    recent descent directions -- so sampling concentrates on the few directions
    the descent actually travels (the suite's trajectory PCA puts that at 2--3).
    The update is plain gradient descent, as in the paper: Adam's per-coordinate
    rescaling would undo the concentration (``openai_es`` is the Adam variant
    without guidance).
    """
    return _antithetic_es(
        problem,
        budget,
        rng,
        x0,
        sigma0,
        popsize,
        lr,
        guide_k,
        alpha,
        use_adam=False,
        kw=kw,
    )


# ---------------------------------------------------------------------------
# low-rank evolution strategies: Rm-ES and MMES
# ---------------------------------------------------------------------------
class _PopulationSuccessRule:
    """PSR step-size control (Li & Zhang, 2018), shared by Rm-ES and MMES.

    Ranks the current generation against the previous one: if the new
    offspring outrank the old ones more often than the target rate ``q_star``,
    sigma grows; otherwise it shrinks.
    """

    def __init__(self, w: np.ndarray, q_star=0.3, c_s=0.3, d_sigma=1.0) -> None:
        self.w, self.q_star, self.c_s, self.d_sigma = w, q_star, c_s, d_sigma
        self.s = 0.0
        self.prev: np.ndarray | None = None

    def update(self, sigma: float, fitness: np.ndarray) -> float:
        cur = np.sort(fitness)
        if self.prev is not None:
            lam = cur.size
            both = np.concatenate([self.prev, cur])
            ranks = np.empty(both.size)
            ranks[np.argsort(both, kind="stable")] = np.arange(both.size)
            mu = self.w.size
            q = float(self.w @ (ranks[:mu] - ranks[lam : lam + mu])) / lam
            self.s = (1 - self.c_s) * self.s + self.c_s * (q - self.q_star)
            sigma *= math.exp(self.s / self.d_sigma)
        self.prev = cur
        return float(np.clip(sigma, 1e-16, 1e4))


def rm_es(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    sigma0: float | None = None,
    popsize: int | None = None,
    memory: int = 2,
    interval: int | None = None,
    **kw,
) -> np.ndarray:
    """Rm-ES (Li & Zhang, 2018): rank-m covariance from stored evolution paths.

    The covariance is ``(1 - c1)^m I + c1 * sum_j (1 - c1)^(m-j) p_j p_j^T``
    over ``m`` evolution paths snapshotted every ``interval`` generations, and
    is never formed: a sample costs O(m n).  Step size follows the population
    success rule.  ``m = 2`` matches the paper's observation that a couple of
    directions carry most of the useful structure.
    """
    f = _BudgetedProblem(problem, budget)
    n = problem.meta_data.n_variables
    xmean = _start(problem, rng, x0, kw)
    sigma = float(sigma0 if sigma0 is not None else default_sigma0(xmean))
    lam = int(popsize or 4 + math.floor(3 * math.log(n)))
    mu, w, mueff = _cma_weights(n, lam)
    c1 = 1.0 / (3.0 * math.sqrt(n) + 5.0)
    cc = 2.0 / (n + 5.0)
    T = int(interval or max(1, n // 10))
    psr = _PopulationSuccessRule(w)

    pc = np.zeros(n)
    paths: deque = deque(maxlen=int(memory))
    generation = 0
    try:
        while f.remaining > 0:
            z = rng.standard_normal((lam, n))
            k = len(paths)
            y = math.sqrt((1 - c1) ** k) * z
            for j, p in enumerate(paths):  # oldest first
                r = rng.standard_normal(lam)
                y += math.sqrt(c1 * (1 - c1) ** (k - 1 - j)) * np.outer(r, p)
            fitness = f.batch(xmean + sigma * y)
            order = np.argsort(fitness)[:mu]
            step = w @ y[order]
            xmean = xmean + sigma * step
            pc = (1 - cc) * pc + math.sqrt(cc * (2 - cc) * mueff) * step
            generation += 1
            if generation % T == 0:
                paths.append(pc.copy())
            sigma = psr.update(sigma, fitness)
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, xmean)


def mmes(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    sigma0: float | None = None,
    popsize: int | None = None,
    memory: int | None = None,
    mix: int | None = None,
    gamma: float = 0.5,
    interval: int | None = None,
    **kw,
) -> np.ndarray:
    """Mixture-model ES (He et al., 2021), compact version.

    Keeps ``m ~ 2 sqrt(n)`` evolution-path snapshots and samples each offspring
    from a *random mixture* of ``l`` of them plus an isotropic part,
    ``sqrt(1 - gamma) z + sqrt(gamma / l) sum_j r_j p_j``, with mirrored pairs
    and the population success rule.  The low-rank structure comes from many
    paths, but each sample pays only O(l n).
    """
    f = _BudgetedProblem(problem, budget)
    n = problem.meta_data.n_variables
    xmean = _start(problem, rng, x0, kw)
    sigma = float(sigma0 if sigma0 is not None else default_sigma0(xmean))
    lam = int(popsize or 4 + math.floor(3 * math.log(n)))
    lam += lam % 2  # mirrored pairs
    mu, w, mueff = _cma_weights(n, lam)
    m = int(memory or 2 * math.ceil(math.sqrt(n)))
    l_mix = int(mix or max(1, math.ceil(math.log(n))))
    cc = 2.0 / (n + 5.0)
    T = int(interval or max(1, n // 20))
    psr = _PopulationSuccessRule(w)

    pc = np.zeros(n)
    paths: deque = deque(maxlen=m)
    generation = 0
    try:
        while f.remaining > 0:
            half = lam // 2
            z = rng.standard_normal((half, n))
            if paths:
                P = np.array(paths)
                y = math.sqrt(1 - gamma) * z
                for i in range(half):
                    pick = rng.integers(0, len(P), size=l_mix)
                    r = rng.standard_normal(l_mix)
                    # Normalize the paths to unit RMS so gamma is a variance share.
                    norms = np.linalg.norm(P[pick], axis=1, keepdims=True) / math.sqrt(n)
                    y[i] += math.sqrt(gamma / l_mix) * (r @ (P[pick] / np.maximum(norms, 1e-12)))
            else:
                y = z
            y = np.concatenate([y, -y])
            fitness = f.batch(xmean + sigma * y)
            order = np.argsort(fitness)[:mu]
            step = w @ y[order]
            xmean = xmean + sigma * step
            pc = (1 - cc) * pc + math.sqrt(cc * (2 - cc) * mueff) * step
            generation += 1
            if generation % T == 0 and np.any(pc):
                paths.append(pc.copy())
            sigma = psr.update(sigma, fitness)
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, xmean)


# ---------------------------------------------------------------------------
# PCA-assisted CMA-ES
# ---------------------------------------------------------------------------
def _weighted_pca(xs: np.ndarray, ys: np.ndarray, var_target: float, max_dim: int):
    """Rank-weighted PCA of evaluated points (as in PCA-BO, Raponi et al. 2020).

    Better points get larger weights, so the components follow where the good
    region extends rather than where sampling happened to scatter.
    """
    order = np.argsort(np.argsort(ys))  # 0 = best
    w = np.log(len(ys) + 1.0) - np.log(order + 1.0)
    w /= w.sum()
    centre = w @ xs
    X = (xs - centre) * np.sqrt(w)[:, None]
    _, s, Vt = np.linalg.svd(X, full_matrices=False)
    var = s**2
    if var.sum() <= 0:
        return None, None
    r = int(np.searchsorted(np.cumsum(var) / var.sum(), var_target) + 1)
    r = max(1, min(r, max_dim, Vt.shape[0]))
    return Vt[:r].T, var[:r]


def pca_cma_es(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    sigma0: float | None = None,
    explore_frac: float = 0.1,
    exploit_frac: float = 0.1,
    var_target: float = 0.95,
    max_dim: int = 20,
    **kw,
) -> np.ndarray:
    """PCA-assisted CMA-ES: alternate full-space search and a learned subspace.

    Each cycle runs LM-MA-ES in the full space, then a rank-weighted PCA of the
    points evaluated so far picks the few directions the good points spread
    along (enough for ``var_target`` of their variance, at most ``max_dim``),
    and full CMA-ES searches that subspace from the incumbent.  The idea is the
    black-box counterpart of the suite's trajectory-PCA result; the PCA step
    follows PCA-BO (Raponi et al., 2020) with CMA-ES in place of the GP.
    """
    n = problem.meta_data.n_variables
    f = _Recording(problem, budget, keep=max(20 * n, 2000))
    x = _start(problem, rng, x0, kw)
    sigma = float(sigma0 if sigma0 is not None else default_sigma0(x))
    explore = max(1, int(explore_frac * budget))
    exploit = max(1, int(exploit_frac * budget))
    full = _View(f)

    try:
        f(x)
        first = True
        while f.remaining > 0:
            start = f.best_x if f.best_x is not None else x
            used_before = f.used
            _run_inner(
                lm_ma_es, full, 2 * explore if first else explore, rng, x0=start, sigma0=sigma
            )
            first = False
            fresh = min(f.used - used_before, len(f.xs))
            if fresh > 1:
                # Carry the scale the search settled at into the next phases:
                # the spread of the last quarter of the phase's samples.
                tail = np.array(list(f.xs)[-max(2, fresh // 4) :])
                sigma = max(float(np.sqrt(np.mean(np.var(tail, axis=0)))), 1e-8)

            xs, ys = np.array(f.xs), np.array(f.ys)
            basis, var = _weighted_pca(xs, ys, var_target, max_dim)
            if basis is None:
                continue
            view = _View(f, anchor=f.best_x.copy(), basis=basis)
            z_sigma = max(float(np.sqrt(var.mean() / max(len(ys), 1)) * 3.0), sigma)
            _run_inner(cma_es, view, exploit, rng, x0=np.zeros(basis.shape[1]), sigma0=z_sigma)
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, x)


# ---------------------------------------------------------------------------
# fixed random embeddings: REMEDA and X-REGO
# ---------------------------------------------------------------------------
def _embedding_dim(n: int, dim: int | None) -> int:
    return int(min(n, dim if dim is not None else max(10, n // 3)))


def _gaussian_embedding(n: int, d: int, rng) -> np.ndarray:
    """Columns scaled so each coordinate of ``A z`` has the variance of z's."""
    return rng.standard_normal((n, d)) / math.sqrt(d)


def remeda(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    sigma0: float | None = None,
    dim: int | None = None,
    popsize: int | None = None,
    select: float = 0.3,
    rate: float = 0.1,
    **kw,
) -> np.ndarray:
    """REMEDA (Sanyang & Kaban, 2016): a Gaussian EDA in one random embedding.

    The search space is fixed at ``x = x0 + A z`` with ``z`` in R^d (default
    ``d = max(10, n // 3)``), and a full-covariance Gaussian EDA fits the best
    ``select`` fraction each generation.  Being a *fixed* subspace, it can only
    succeed if a solution lies inside it -- the contrast case for the
    learned-subspace methods.

    Plain EMNA (re-fit the covariance of the selected points around their own
    mean) collapses within a few dozen generations here and stalls near the
    starting loss.  So the covariance is estimated around the *previous* mean,
    which keeps the mean shift in it as CMA-ES's rank-mu update does, and is
    blended in at learning ``rate``.
    """
    n = problem.meta_data.n_variables
    f = _BudgetedProblem(problem, budget)
    x = _start(problem, rng, x0, kw)
    d = _embedding_dim(n, dim)
    A = _gaussian_embedding(n, d, rng)
    view = _View(f, anchor=x, basis=A)
    lam = int(popsize or max(4 + math.floor(3 * math.log(d)), d))
    keep = max(2, int(select * lam))
    mean = np.zeros(d)
    s0 = float(sigma0 if sigma0 is not None else default_sigma0(x))
    cov = s0**2 * np.eye(d)
    floor = (1e-6 * s0) ** 2

    try:
        f(x)
        while f.remaining > 0:
            L = np.linalg.cholesky(cov + floor * np.eye(d))
            Z = mean + rng.standard_normal((lam, d)) @ L.T
            vals = np.array([view(z) for z in Z])
            best = Z[np.argsort(vals)[:keep]]
            diff = best - mean  # around the previous mean, see docstring
            cov = (1 - rate) * cov + rate * (diff.T @ diff / keep)
            mean = best.mean(axis=0)
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, x)


def x_rego(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    sigma0: float | None = None,
    dim: int | None = None,
    slice_frac: float = 0.1,
    **kw,
) -> np.ndarray:
    """X-REGO (Cartis, Massart & Otemissov, 2023) with CMA-ES as local solver.

    Repeatedly draws a *new* random embedding anchored at the incumbent,
    ``x = x_best + A z``, and runs CMA-ES in it for ``slice_frac`` of the
    budget.  Each subspace is fixed while searched, but chaining them lets the
    search leave any single one -- between REMEDA (one embedding) and the
    learned-subspace methods.
    """
    n = problem.meta_data.n_variables
    f = _BudgetedProblem(problem, budget)
    x = _start(problem, rng, x0, kw)
    d = _embedding_dim(n, dim)
    s = float(sigma0 if sigma0 is not None else default_sigma0(x))
    chunk = max(1, int(slice_frac * budget))
    try:
        f(x)
        while f.remaining > 0:
            anchor = (f.best_x if f.best_x is not None else x).copy()
            view = _View(f, anchor=anchor, basis=_gaussian_embedding(n, d, rng))
            _run_inner(cma_es, view, chunk, rng, x0=np.zeros(d), sigma0=s)
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, x)


# ---------------------------------------------------------------------------
# trust-region Bayesian optimization: TuRBO and BAxUS
# ---------------------------------------------------------------------------
def _matern52(sq_dist: np.ndarray, ell: float) -> np.ndarray:
    r = np.sqrt(np.maximum(sq_dist, 0.0)) * (math.sqrt(5.0) / ell)
    return (1.0 + r + r * r / 3.0) * np.exp(-r)


def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.sum(A * A, axis=1)[:, None] + np.sum(B * B, axis=1)[None, :] - 2.0 * A @ B.T


class _GP:
    """Zero-mean GP on standardized targets, isotropic Matern-5/2.

    The length scale is picked from a log grid by marginal likelihood -- cheap,
    deterministic, and enough to rank Thompson candidates inside a trust region.
    """

    NOISE = 1e-4

    def __init__(self, X: np.ndarray, y: np.ndarray, scale: float) -> None:
        self.X = X
        self.mu, self.sd = float(y.mean()), float(y.std() or 1.0)
        t = (y - self.mu) / self.sd
        D = _sq_dists(X, X)
        best = None
        for ell in scale * np.geomspace(0.05, 5.0, 7):
            K = _matern52(D, ell) + self.NOISE * np.eye(len(X))
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                continue
            a = np.linalg.solve(L.T, np.linalg.solve(L, t))
            nll = 0.5 * t @ a + np.log(np.diag(L)).sum()
            if best is None or nll < best[0]:
                best = (nll, ell, L, a)
        if best is None:  # pragma: no cover - only with duplicated points
            raise np.linalg.LinAlgError("GP fit failed")
        _, self.ell, self.L, self.alpha = best

    def sample(self, C: np.ndarray, rng, draws: int) -> np.ndarray:
        """Independent posterior draws per candidate, shape (draws, len(C))."""
        Kc = _matern52(_sq_dists(C, self.X), self.ell)
        mean = Kc @ self.alpha
        v = np.linalg.solve(self.L, Kc.T)
        var = np.maximum(1.0 - np.sum(v * v, axis=0), 1e-12)
        out = mean + np.sqrt(var) * rng.standard_normal((draws, len(C)))
        return out * self.sd + self.mu


class _TrustRegion:
    """TuRBO-1 trust-region bookkeeping (Eriksson et al., 2019)."""

    L_INIT, L_MIN, L_MAX = 0.8, 0.5**7, 1.6

    def __init__(self, dim: int, batch: int) -> None:
        self.length = self.L_INIT
        self.succ = self.fail = 0
        self.succ_tol = 3
        self.fail_tol = int(math.ceil(max(4.0 / batch, dim / batch)))

    def update(self, improved: bool) -> None:
        if improved:
            self.succ, self.fail = self.succ + 1, 0
        else:
            self.succ, self.fail = 0, self.fail + 1
        if self.succ >= self.succ_tol:
            self.length, self.succ = min(2.0 * self.length, self.L_MAX), 0
        elif self.fail >= self.fail_tol:
            self.length, self.fail = self.length / 2.0, 0

    @property
    def collapsed(self) -> bool:
        return self.length < self.L_MIN


def _turbo_step(Z, Y, tr: _TrustRegion, rng, batch, n_cand, max_data) -> np.ndarray:
    """Propose ``batch`` points by Thompson sampling inside the trust region."""
    dim = Z.shape[1]
    centre = Z[int(np.argmin(Y))]
    # Fit on the points nearest the centre -- the GP only has to be right
    # locally, and this caps the cubic cost.
    near = np.argsort(np.sum((Z - centre) ** 2, axis=1))[:max_data]
    gp = _GP(Z[near], Y[near], scale=tr.length * math.sqrt(dim))

    half = tr.length / 2.0
    pert = rng.uniform(centre - half, centre + half, size=(n_cand, dim))
    # TuRBO's perturbation mask: in high dimension change only ~20 coordinates
    # per candidate, so candidates stay near the centre along most axes.
    mask = rng.random((n_cand, dim)) <= min(20.0 / dim, 1.0)
    empty = ~mask.any(axis=1)
    mask[empty, rng.integers(0, dim, size=int(empty.sum()))] = True
    cand = np.where(mask, pert, centre)

    samples = gp.sample(cand, rng, draws=batch)
    chosen: list[int] = []
    for row in samples:
        row = row.copy()
        row[chosen] = np.inf
        chosen.append(int(np.argmin(row)))
    return cand[chosen]


def _evaluate(view: _View, Z: np.ndarray) -> np.ndarray:
    return np.array([view(z) for z in Z])


def _improved(new: np.ndarray, best: float) -> bool:
    return bool(new.size) and float(new.min()) < best - 1e-3 * abs(best)


def turbo(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    batch: int = 16,
    n_init: int | None = None,
    n_cand: int = 1000,
    max_data: int = 200,
    scale: float | None = None,
    **kw,
) -> np.ndarray:
    """TuRBO-1 (Eriksson et al., 2019): trust-region Bayesian optimization.

    A local GP inside a box-shaped trust region that doubles after repeated
    successes and halves after repeated failures; a collapsed region restarts
    from a fresh network initialization.  Coordinates are measured in units of
    ``scale`` (default ten initial step sizes), so the trust region starts at
    the size of the basin the initialization sits in, not a box.
    """
    n = problem.meta_data.n_variables
    f = _BudgetedProblem(problem, budget)
    x = _start(problem, rng, x0, kw)
    try:
        while f.remaining > 0:
            s = float(scale if scale is not None else 10.0 * default_sigma0(x))
            view = _View(f, anchor=x, basis=s * np.eye(n))
            tr = _TrustRegion(n, batch)
            k = int(n_init or min(2 * n, max(10, budget // 20), 100))
            Z = np.vstack([np.zeros(n), rng.uniform(-0.4, 0.4, size=(k - 1, n))])
            Y = _evaluate(view, Z)
            while f.remaining > 0 and not tr.collapsed:
                q = min(batch, f.remaining)
                Zn = _turbo_step(Z, Y, tr, rng, q, n_cand, max_data)
                Yn = _evaluate(view, Zn)
                tr.update(_improved(Yn, float(Y.min())))
                Z, Y = np.vstack([Z, Zn]), np.concatenate([Y, Yn])
            x = initial_point(problem, rng, kw.get("x0_mode", "init"))
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, x)


class _CountSketch:
    """BAxUS's nested embedding: each input coordinate maps to one target bin.

    ``x = anchor + scale * S z`` with ``S[i, bin(i)] = sign(i)``.  Splitting
    divides every bin's inputs among ``b`` child bins that inherit the parent's
    value, so every point already evaluated keeps its image -- observations
    survive the dimension increase.
    """

    def __init__(self, n: int, d: int, rng) -> None:
        self.n = n
        self.sign = rng.choice([-1.0, 1.0], size=n)
        self.bins = rng.permutation(np.arange(n) % d)
        self.d = d

    def matrix(self) -> np.ndarray:
        S = np.zeros((self.n, self.d))
        S[np.arange(self.n), self.bins] = self.sign
        return S

    def split(self, b: int, rng, Z: np.ndarray) -> np.ndarray:
        """Grow to up to ``b * d`` bins; return ``Z`` re-expressed in them."""
        new_bins = np.empty(self.n, dtype=int)
        parent: list[int] = []
        for old in range(self.d):
            members = rng.permutation(np.flatnonzero(self.bins == old))
            for chunk in np.array_split(members, min(b, len(members))):
                new_bins[chunk] = len(parent)
                parent.append(old)
        self.bins, self.d = new_bins, len(parent)
        return Z[:, parent]


def baxus(
    problem,
    budget: int,
    rng: np.random.Generator,
    x0=None,
    batch: int = 16,
    d_init: int | None = None,
    split: int = 3,
    n_cand: int = 1000,
    max_data: int = 200,
    scale: float | None = None,
    **kw,
) -> np.ndarray:
    """BAxUS (Papenmeier, Nardi & Poloczek, 2022): TuRBO in a growing subspace.

    Starts TuRBO in a small count-sketch embedding (default ``d = n // 27``,
    so three ``split=3`` steps reach the full dimension) and, each time the
    trust region collapses, splits every target dimension -- keeping all
    observations -- until the embedding is the full space.  It probes how small
    a subspace the *start* of the search can live in.
    """
    n = problem.meta_data.n_variables
    f = _BudgetedProblem(problem, budget)
    x = _start(problem, rng, x0, kw)
    d0 = int(min(n, d_init or max(2, n // split**3)))
    try:
        while f.remaining > 0:
            s = float(scale if scale is not None else 10.0 * default_sigma0(x))
            sketch = _CountSketch(n, d0, rng)
            view = _View(f, anchor=x, basis=s * sketch.matrix())
            k = int(min(2 * d0 + 1, max(5, budget // 50)))
            Z = np.vstack([np.zeros(d0), rng.uniform(-0.4, 0.4, size=(k - 1, d0))])
            Y = _evaluate(view, Z)
            tr = _TrustRegion(sketch.d, batch)
            while f.remaining > 0:
                if tr.collapsed:
                    if sketch.d >= n:
                        break  # full space exhausted: restart elsewhere
                    Z = sketch.split(split, rng, Z)
                    view = _View(f, anchor=x, basis=s * sketch.matrix())
                    tr = _TrustRegion(sketch.d, batch)
                q = min(batch, f.remaining)
                Zn = _turbo_step(Z, Y, tr, rng, q, n_cand, max_data)
                Yn = _evaluate(view, Zn)
                tr.update(_improved(Yn, float(Y.min())))
                Z, Y = np.vstack([Z, Zn]), np.concatenate([Y, Yn])
            x = initial_point(problem, rng, kw.get("x0_mode", "init"))
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, x)


# ---------------------------------------------------------------------------
# VkD-CMA-ES via pycma
# ---------------------------------------------------------------------------
def vkd_cma_es(
    problem, budget: int, rng: np.random.Generator, x0=None, sigma0=None, **kw
) -> np.ndarray:
    """VkD-CMA-ES (Akimoto & Hansen, 2016) via pycma's reference sampler.

    Covariance restricted to ``D (I + V V^T) D`` with ``V`` of rank ``k``, and
    ``k`` itself adapted online -- CMA-ES that *learns* how many directions the
    landscape needs.  Needs the optional ``cma`` package.
    """
    try:
        import cma
        from cma.restricted_gaussian_sampler import GaussVkDSampler
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("vkd_cma_es requires the optional `cma` package.") from exc

    f = _BudgetedProblem(problem, budget)
    start = _start(problem, rng, x0, kw)
    sigma = float(sigma0 if sigma0 is not None else default_sigma0(start))
    base = {"maxfevals": budget, "seed": int(rng.integers(1, 1 << 30)), "verbose": -9}
    if not f.unconstrained:
        base["bounds"] = [list(f.lb), list(f.ub)]
    opts = GaussVkDSampler.extend_cma_options(base)
    es = cma.CMAEvolutionStrategy(list(start), sigma, opts)
    try:
        while not es.stop() and f.remaining > 0:
            xs = es.ask()
            es.tell(xs, [f(np.asarray(xi)) for xi in xs])
    except _BudgetedProblem.Exhausted:
        pass
    return _finish(f, start)


#: Name -> solver, merged into ``gaab.optimizers.OPTIMIZERS``.
LOW_DIM_OPTIMIZERS = {
    "openai_es": openai_es,
    "guided_es": guided_es,
    "rm_es": rm_es,
    "mmes": mmes,
    "pca_cma_es": pca_cma_es,
    "remeda": remeda,
    "x_rego": x_rego,
    "turbo": turbo,
    "baxus": baxus,
    "vkd_cma_es": vkd_cma_es,
}
