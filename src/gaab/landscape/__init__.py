"""Fitness-landscape diagnostics: plateaus, saddle points, and local optima.

The grokking objectives ship exact gradients (``model.loss_and_grad``), so their
landscapes can be characterized *rigorously* rather than through surrogate
features: a Hessian is a finite difference of the analytic gradient (``n``
gradient calls for the full ``n x n`` matrix, cheap at ``n <= 200``), and its
eigen-spectrum tells local minimum from saddle directly.

Three questions, three tools:

* **Plateaus** -- how much of the landscape is (near) flat?  ``gradient_norms``
  samples ``||grad f||``; a large fraction near zero, together with the flat
  stretches in ``line_profile`` / ``plane_slice``, is the evidence.
* **Local optima** -- does gradient descent from different starts reach
  *different* objective levels?  ``restart_minima`` runs many descents;
  distinct converged values (and barriers between them, ``line_profile``) mean
  multiple basins.
* **Saddle points** -- do the critical points have negative curvature?
  ``find_critical_point`` lands on a point with ``||grad|| ~ 0`` of arbitrary
  index (it minimizes ``||grad||^2``), and ``spectrum`` counts the negative
  Hessian eigenvalues -- the saddle index.
"""

from __future__ import annotations

from gaab.landscape.critical import (
    Descent,
    count_distinct,
    descend_to_minimum,
    find_critical_point,
    restart_minima,
)
from gaab.landscape.curvature import Spectrum, hessian, hessian_vector_product, spectrum
from gaab.landscape.figure import (
    descent_path,
    hessian_eigen_plane,
    problem_figure,
    trajectory_pca_plane,
    trajectory_variance,
)
from gaab.landscape.probes import (
    characterize,
    gradient_norms,
    line_profile,
    plane_slice,
    sample_points,
)

__all__ = [
    "Descent",
    "Spectrum",
    "characterize",
    "count_distinct",
    "descend_to_minimum",
    "descent_path",
    "find_critical_point",
    "gradient_norms",
    "hessian",
    "hessian_eigen_plane",
    "hessian_vector_product",
    "line_profile",
    "plane_slice",
    "problem_figure",
    "restart_minima",
    "sample_points",
    "spectrum",
    "trajectory_pca_plane",
    "trajectory_variance",
]
