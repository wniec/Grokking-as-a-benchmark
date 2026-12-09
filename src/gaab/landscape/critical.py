"""Descents to minima and to critical points of arbitrary index."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gaab.landscape.curvature import _grad, hessian_vector_product
from gaab.objective import GrokkingObjective


@dataclass
class Descent:
    theta: np.ndarray
    objective: float
    grad_norm: float
    steps: int
    trajectory: np.ndarray  # (k, 2): step, objective at sampled points


def _adam(obj, theta, steps, lr, sample_every, tol):
    theta = np.array(theta, dtype=np.float64, copy=True)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    traj = []
    grad_norm = np.inf
    for t in range(1, steps + 1):
        loss, g = obj.loss_and_grad(theta)
        grad_norm = float(np.linalg.norm(g))
        if t == 1 or t % sample_every == 0:
            traj.append((t, loss))
        if not np.isfinite(loss) or grad_norm < tol:
            break
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        theta = theta - lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return theta, grad_norm, t, np.array(traj)


def descend_to_minimum(
    obj: GrokkingObjective,
    theta0: np.ndarray,
    steps: int = 20_000,
    lr: float = 1e-2,
    sample_every: int = 100,
    tol: float = 1e-6,
) -> Descent:
    """Adam descent until the gradient is tiny -- lands in a local basin."""
    theta, gn, t, traj = _adam(obj, theta0, steps, lr, sample_every, tol)
    return Descent(theta, float(obj(theta)), gn, t, traj)


def find_critical_point(
    obj: GrokkingObjective,
    theta0: np.ndarray,
    steps: int = 500,
    eps: float = 1e-5,
    tol: float = 1e-7,
) -> Descent:
    """Minimize ``phi = 1/2 ||grad f||^2`` to reach a critical point of *any* index.

    Ordinary descent only finds minima; ``phi`` has gradient ``H g`` (one extra
    Hessian-vector product per step), so following it can settle on a saddle,
    which is what exposes the negative-curvature structure.  A backtracking line
    search on ``phi`` keeps it stable regardless of the local conditioning that
    made a fixed step size diverge.
    """
    theta = np.array(theta0, dtype=np.float64, copy=True)
    g = _grad(obj, theta)
    phi = 0.5 * float(g @ g)
    step = 1.0
    t = 0
    for t in range(1, steps + 1):  # noqa: B007 -- t is reported after the loop
        grad_norm = float(np.linalg.norm(g))
        if grad_norm < tol:
            break
        direction = hessian_vector_product(obj, theta, g, eps)  # grad(phi) = H g
        dnorm = float(np.linalg.norm(direction))
        if dnorm < 1e-30:
            break
        # Backtracking: shrink the step until phi actually decreases.
        accepted = False
        for _ in range(30):
            cand = theta - step * direction
            g_cand = _grad(obj, cand)
            phi_cand = 0.5 * float(g_cand @ g_cand)
            if phi_cand < phi:
                theta, g, phi = cand, g_cand, phi_cand
                step *= 1.5  # grow again while it keeps working
                accepted = True
                break
            step *= 0.5
        if not accepted:  # cannot make progress -> we are at a critical point
            break
    return Descent(theta, float(obj(theta)), float(np.linalg.norm(g)), t, np.empty((0, 2)))


def restart_minima(
    obj: GrokkingObjective,
    n_restarts: int = 32,
    scale: float = 1.0,
    seed: int = 0,
    steps: int = 20_000,
    lr: float = 1e-2,
) -> list[Descent]:
    """Descend from many random initializations -- one basin per restart."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_restarts):
        theta0 = obj.initial_theta(seed=int(rng.integers(1 << 30)), scale=scale)
        out.append(descend_to_minimum(obj, theta0, steps=steps, lr=lr))
    return out


def count_distinct(values, rel_tol: float = 1e-3) -> int:
    """Number of distinct objective levels among converged descents."""
    vals = np.sort(np.asarray(values, dtype=np.float64))
    if len(vals) == 0:
        return 0
    scale = max(abs(vals[0]), 1e-9)
    distinct = 1
    ref = vals[0]
    for x in vals[1:]:
        if abs(x - ref) > rel_tol * scale:
            distinct += 1
            ref = x
    return distinct
