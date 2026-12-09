"""Sampling probes: gradient norms, line profiles, 2D slices, and a one-call summary."""

from __future__ import annotations

import numpy as np

from gaab.landscape.critical import (
    count_distinct,
    find_critical_point,
    restart_minima,
)
from gaab.landscape.curvature import hessian, spectrum
from gaab.objective import GrokkingObjective


def gradient_norms(obj: GrokkingObjective, thetas: np.ndarray) -> np.ndarray:
    return np.array([np.linalg.norm(obj.loss_and_grad(t)[1]) for t in np.atleast_2d(thetas)])


def sample_points(obj, n_points, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return np.array(
        [obj.initial_theta(seed=int(rng.integers(1 << 30)), scale=scale) for _ in range(n_points)]
    )


def line_profile(
    obj: GrokkingObjective,
    a: np.ndarray,
    b: np.ndarray,
    n: int = 101,
    extend: float = 0.0,
):
    """Objective along the segment ``a -> b`` (optionally extended past the ends).

    A flat stretch is a plateau; a bump between two minima is a barrier that
    proves they sit in different basins.
    """
    lo, hi = -extend, 1.0 + extend
    alphas = np.linspace(lo, hi, n)
    a, b = np.asarray(a, float), np.asarray(b, float)
    values = np.array([obj(a + alpha * (b - a)) for alpha in alphas])
    return alphas, values


def characterize(
    obj: GrokkingObjective,
    restarts: int = 16,
    n_critical: int = 10,
    descent_steps: int = 10_000,
    critical_steps: int = 150,
    seed: int = 0,
) -> dict:
    """Scalar plateau / saddle / local-optima metrics for one objective.

    Shared by the single-problem figures and the suite-wide sweep, so the two
    report the same numbers.  Everything here is a population-summarisable
    scalar; the figure script computes the extra curves it needs separately.
    """
    descents = restart_minima(obj, n_restarts=restarts, seed=seed, steps=descent_steps)
    finals = np.array([d.objective for d in descents])
    global_f = float(finals.min())
    reached = finals <= global_f + 1e-2 * max(abs(global_f), 1.0)
    best = min(descents, key=lambda d: d.objective)
    min_spec = spectrum(hessian(obj, best.theta))

    rng = np.random.default_rng(seed + 1)
    saddle_indices, kinds = [], []
    for _ in range(n_critical):
        cp = find_critical_point(
            obj,
            obj.initial_theta(seed=int(rng.integers(1 << 30)), scale=1.0),
            steps=critical_steps,
        )
        if cp.grad_norm < 0.2:  # keep only genuine (near-)critical points
            sp = spectrum(hessian(obj, cp.theta))
            saddle_indices.append(sp.index)
            kinds.append(sp.kind)

    return {
        "n_variables": int(obj.n_variables),
        "n_descents": len(finals),
        "n_distinct_minima": count_distinct(finals, rel_tol=1e-2),
        "frac_reached_global": float(reached.mean()),
        "global_objective": round(global_f, 5),
        "worst_basin_gap": round(float(finals.max() - global_f), 5),
        "n_critical_points": len(saddle_indices),
        "frac_saddles": float(np.mean([k == "saddle" for k in kinds])) if kinds else float("nan"),
        "median_saddle_index": float(np.median(saddle_indices)) if saddle_indices else float("nan"),
        "min_index": round(min_spec.index, 4),
        "min_flat_directions": int(min_spec.n_flat),
    }


def plane_slice(
    obj: GrokkingObjective,
    center: np.ndarray,
    span: float = 1.0,
    n: int = 41,
    seed: int = 0,
):
    """Objective on a 2D grid over two random orthonormal directions.

    ``span`` is measured in units of the center's norm, so the window matches
    the scale the optimizer actually lives at.
    """
    rng = np.random.default_rng(seed)
    center = np.asarray(center, float)
    d = center.size
    u = rng.standard_normal(d)
    u /= np.linalg.norm(u)
    w = rng.standard_normal(d)
    w -= (w @ u) * u
    w /= np.linalg.norm(w)

    radius = span * (np.linalg.norm(center) + 1.0)
    ts = np.linspace(-radius, radius, n)
    Z = np.empty((n, n))
    for i, a in enumerate(ts):
        for j, b in enumerate(ts):
            Z[i, j] = obj(center + a * u + b * w)
    return ts, Z
