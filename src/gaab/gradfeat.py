"""Gradient-based landscape features, computed at a sample of points.

Malan & Munoz (GECCO '25) list *gradient* features as the missing piece of
flacco-style landscape analysis for neural-network training: steep gradients
are what Engelbrecht & Gouldie found to separate problems where metaheuristics
beat gradient descent, and no ELA feature measures them.  Every GaaB comparison
suite but BBOB has exact analytic gradients, so we can measure them directly
(and BBOB by central finite differences).

Normalization -- what makes the features comparable across suites, regions
and dimensions.  Points are given in *unit-variance design coordinates* ``c``
(``x = center + scale * c``, with ``c`` standard normal for a network's
initialization region or unit-variance uniform for a box), gradients are taken
with respect to ``c``, and ``f`` is z-scored over the sample:

    g(c) = grad_c f / sd(f)

For any *linear* ``f = a . x`` and independent unit-variance coordinates,
``sd(f) = ||a * scale||`` and ``||g|| = 1`` exactly, whatever ``d``, the region
or its shape.  ``rel = ||g||`` is therefore "how steep, relative to a plane":
``rel << 1`` is a plateau (neutrality), ``rel >> 1`` a cliff.

Features (``grad.`` prefix):

``log_rel_mean / _sd / _q10 / _q50 / _q90``
    distribution of ``log10 rel`` -- the exact-gradient analogue of Malan &
    Engelbrecht's ``G_avg`` / ``G_dev`` (which estimate it by finite differences
    along random walks);
``cv``           ``sd(rel) / mean(rel)``: how uneven the steepness is;
``flat_frac``    fraction of points with ``rel < 0.1`` (plateaus);
``steep_frac``   fraction with ``rel > 10`` (cliffs);
``nn_cos``       mean cosine between the gradients at each point and at its
                 nearest sample neighbour -- coherence of the gradient field
                 (smooth, structured landscapes -> high; rugged -> ~0);
``best_cos``     mean cosine between ``-g(u)`` and the direction to the best
                 sample point -- does steepest descent point at the best region?
                 (a funnel / global structure -> high; none -> ~0);
``best_cos_pos`` fraction of points where that cosine is positive.

:func:`train_test_alignment` compares two landscapes on the same points
(GaaB's train objective vs its held-out loss): rank correlation of the values
and mean cosine of the gradients.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

#: ``||g||`` of any linear function in unit-variance coordinates, after z-scoring ``f``.
LINEAR_NORM = 1.0


def normalized_gradients(G: np.ndarray, y: np.ndarray, scale=1.0) -> np.ndarray:
    """Gradients -> gradients of the z-scored ``f`` in the design coordinates.

    ``G`` is taken with respect to the design coordinates already when
    ``scale = 1``; pass ``scale = dx/dc`` to convert native-coordinate gradients.
    """
    sd = float(np.std(y))
    return np.asarray(G, dtype=float) * (np.asarray(scale) / (sd if sd > 0 else 1.0))


def _nearest_neighbours(U: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Index of each row's nearest other row (Euclidean), in O(n) memory chunks."""
    sq = np.einsum("ij,ij->i", U, U)
    nn = np.empty(len(U), dtype=np.int64)
    for s in range(0, len(U), chunk):
        block = U[s : s + chunk]
        d2 = sq[s : s + chunk, None] - 2.0 * block @ U.T + sq[None, :]
        d2[np.arange(len(block)), np.arange(s, s + len(block))] = np.inf
        nn[s : s + chunk] = np.argmin(d2, axis=1)
    return nn


def _cos(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(A, axis=1)
    nb = np.linalg.norm(B, axis=1)
    ok = (na > 0) & (nb > 0)
    out = np.full(len(A), np.nan)
    out[ok] = np.einsum("ij,ij->i", A[ok], B[ok]) / (na[ok] * nb[ok])
    return out


def gradient_features(C: np.ndarray, y: np.ndarray, G: np.ndarray, scale=1.0) -> dict[str, float]:
    """Gradient features of one landscape at design points ``C`` (see module doc).

    ``C`` are unit-variance design coordinates and ``G`` the gradients with
    respect to them (or native gradients with ``scale = dx/dc``).
    """
    U = np.asarray(C, dtype=float)
    y = np.asarray(y, dtype=float)
    g = normalized_gradients(G, y, scale)
    rel = np.linalg.norm(g, axis=1) / LINEAR_NORM
    log_rel = np.log10(np.maximum(rel, 1e-300))
    nn = _nearest_neighbours(U)
    best = U[int(np.argmin(y))]
    to_best = best[None, :] - U
    bc = _cos(-g, to_best)
    feats = {
        "grad.log_rel_mean": float(np.mean(log_rel)),
        "grad.log_rel_sd": float(np.std(log_rel)),
        "grad.log_rel_q10": float(np.quantile(log_rel, 0.1)),
        "grad.log_rel_q50": float(np.quantile(log_rel, 0.5)),
        "grad.log_rel_q90": float(np.quantile(log_rel, 0.9)),
        "grad.cv": float(np.std(rel) / max(np.mean(rel), 1e-300)),
        "grad.flat_frac": float(np.mean(rel < 0.1)),
        "grad.steep_frac": float(np.mean(rel > 10.0)),
        "grad.nn_cos": float(np.nanmean(_cos(g, g[nn]))),
        "grad.best_cos": float(np.nanmean(bc)),
        "grad.best_cos_pos": float(np.nanmean(bc > 0)),
    }
    return feats


def train_test_alignment(
    y_train: np.ndarray, y_test: np.ndarray, G_train: np.ndarray, G_test: np.ndarray
) -> dict[str, float]:
    """How alike two landscapes on the same points are (values and gradients)."""
    from scipy.stats import spearmanr

    c = _cos(np.asarray(G_train, float), np.asarray(G_test, float))
    rho = spearmanr(y_train, y_test).statistic
    return {
        "tt.spearman_f": float(rho),
        "tt.grad_cos_mean": float(np.nanmean(c)),
        "tt.grad_cos_q10": float(np.nanquantile(c, 0.1)),
        "tt.grad_cos_neg_frac": float(np.nanmean(c < 0)),
    }


def fd_gradients(f: Callable[[np.ndarray], float], X: np.ndarray, span: float) -> np.ndarray:
    """Central finite-difference gradients (for black-box problems such as BBOB)."""
    X = np.asarray(X, dtype=float)
    h = 1e-6 * span
    G = np.empty_like(X)
    for i, x in enumerate(X):
        for j in range(x.size):
            xp, xm = x.copy(), x.copy()
            xp[j] += h
            xm[j] -= h
            G[i, j] = (f(xp) - f(xm)) / (2.0 * h)
    return G
