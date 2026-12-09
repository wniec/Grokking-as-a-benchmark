"""Curvature: finite-difference Hessian from the analytic gradient, and its spectrum."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gaab.objective import GrokkingObjective


def _grad(obj: GrokkingObjective, theta: np.ndarray) -> np.ndarray:
    return obj.loss_and_grad(theta)[1]


def hessian_vector_product(
    obj: GrokkingObjective, theta: np.ndarray, v: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    """``H v`` by a central difference of the exact gradient -- two grad calls."""
    theta = np.asarray(theta, dtype=np.float64)
    scale = eps * (1.0 + np.linalg.norm(theta)) / max(np.linalg.norm(v), 1e-12)
    return (_grad(obj, theta + scale * v) - _grad(obj, theta - scale * v)) / (2.0 * scale)


def hessian(obj: GrokkingObjective, theta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """The full symmetric Hessian by differencing the gradient along each axis."""
    theta = np.asarray(theta, dtype=np.float64)
    n = theta.size
    step = eps * (1.0 + np.linalg.norm(theta)) / np.sqrt(n)
    H = np.empty((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = step
        H[:, j] = (_grad(obj, theta + e) - _grad(obj, theta - e)) / (2.0 * step)
    return 0.5 * (H + H.T)  # symmetrize away FD asymmetry


@dataclass
class Spectrum:
    """The Hessian eigen-spectrum at a point, and what it says about the point."""

    eigenvalues: np.ndarray
    min: float
    max: float
    n_negative: int
    index: float  # fraction of eigenvalues that are negative
    n_flat: int  # eigenvalues indistinguishable from zero (a flat plateau direction)

    @property
    def kind(self) -> str:
        if self.n_negative == 0:
            return "minimum"
        if self.n_negative == len(self.eigenvalues):
            return "maximum"
        return "saddle"


def spectrum(H: np.ndarray, flat_tol: float = 1e-6) -> Spectrum:
    eig = np.linalg.eigvalsh(H)
    scale = max(abs(eig[0]), abs(eig[-1]), 1e-12)
    tol = flat_tol * scale
    return Spectrum(
        eigenvalues=eig,
        min=float(eig[0]),
        max=float(eig[-1]),
        n_negative=int(np.sum(eig < -tol)),
        index=float(np.mean(eig < -tol)),
        n_flat=int(np.sum(np.abs(eig) <= tol)),
    )
