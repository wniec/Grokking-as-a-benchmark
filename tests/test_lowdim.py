"""Tests for the low-dimensional-structure optimizers in ``gaab.optimizers.lowdim``.

The generic contract (budget, bounds, reproducibility, improvement on a GaaB
problem) is covered for every registered solver by ``test_optimizers.py``.
These tests check the property each method is built around.
"""

import ioh
import numpy as np
import pytest

from gaab.optimizers import (
    DEFAULT_BENCHMARK_OPTIMIZERS,
    LARGE_SCALE,
    LOW_DIMENSIONAL,
    OPTIMIZERS,
    OPTIONAL_OPTIMIZERS,
    _BudgetedProblem,
    cma_es,
    get_optimizer,
    lowdim,
    optional_dependency,
)
from gaab.problem import GrokkingProblem, ProblemSpec

SPEC = ProblemSpec(p=7, embed_dim=4, hidden_dim=8, reg_strength=0.5, activation="quad")


def shifted_sphere(n, centre=1.0):
    """``||x - c||^2`` on an open box, optimum at ``x = c * ones``."""

    class Sphere(ioh.problem.RealSingleObjective):
        def __init__(self):
            super().__init__("sphere", n, 1, True, ioh.RealBounds(n, -1e12, 1e12))

        def evaluate(self, x):
            return float(np.sum((np.asarray(x) - centre) ** 2))

    return Sphere()


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
def test_low_dimensional_methods_are_registered():
    assert set(lowdim.LOW_DIM_OPTIMIZERS) == LOW_DIMENSIONAL
    assert set(OPTIMIZERS) >= LOW_DIMENSIONAL


def test_default_roster_runs_every_non_optional_low_dim_method():
    assert set(DEFAULT_BENCHMARK_OPTIMIZERS) >= LOW_DIMENSIONAL - OPTIONAL_OPTIMIZERS
    assert "vkd_cma_es" not in DEFAULT_BENCHMARK_OPTIMIZERS  # needs `cma`


def test_vkd_is_flagged_as_needing_pycma():
    assert "vkd_cma_es" in OPTIONAL_OPTIMIZERS
    assert optional_dependency("vkd_cma_es") in (None, "cma")


def test_low_rank_es_are_large_scale():
    assert {"rm_es", "mmes", "vkd_cma_es"} <= LARGE_SCALE


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------
def test_view_lifts_through_the_basis_and_spends_the_outer_budget():
    problem = shifted_sphere(6)
    outer = _BudgetedProblem(problem, 50)
    anchor = np.arange(6.0)
    basis = np.eye(6)[:, :2]
    view = lowdim._View(outer, anchor=anchor, basis=basis)
    assert view.meta_data.n_variables == 2
    np.testing.assert_allclose(view.lift([1.0, -1.0]), anchor + [1.0, -1.0, 0, 0, 0, 0])
    view([0.0, 0.0])
    assert outer.used == 1


def test_inner_solver_stops_when_the_outer_budget_runs_out():
    problem = shifted_sphere(8)
    outer = _BudgetedProblem(problem, 120)
    view = lowdim._View(outer, anchor=np.zeros(8), basis=np.eye(8)[:, :3])
    # Ask for far more than is left: the inner solver must stop at the outer cap.
    lowdim._run_inner(cma_es, view, 10_000, np.random.default_rng(0), x0=np.zeros(3))
    assert outer.used == 120
    assert problem.state.evaluations == 120


def test_weighted_pca_recovers_a_planted_subspace():
    rng = np.random.default_rng(0)
    n = 30
    plane = np.linalg.qr(rng.standard_normal((n, 2)))[0]
    xs = rng.standard_normal((400, 2)) @ plane.T + 1e-3 * rng.standard_normal((400, n))
    ys = rng.random(400)
    basis, _ = lowdim._weighted_pca(xs, ys, var_target=0.95, max_dim=10)
    assert basis.shape == (n, 2)
    # The recovered basis spans the planted plane: projection leaves it intact.
    np.testing.assert_allclose(basis @ (basis.T @ plane), plane, atol=1e-2)


def test_count_sketch_split_keeps_every_observation_in_place():
    rng = np.random.default_rng(0)
    n, d = 40, 3
    sketch = lowdim._CountSketch(n, d, rng)
    Z = rng.standard_normal((25, d))
    before = Z @ sketch.matrix().T
    Z2 = sketch.split(3, rng, Z)
    assert sketch.d == 9
    np.testing.assert_allclose(Z2 @ sketch.matrix().T, before)


def test_count_sketch_split_stops_at_the_full_dimension():
    rng = np.random.default_rng(1)
    sketch = lowdim._CountSketch(10, 2, rng)
    Z = np.zeros((1, 2))
    for _ in range(5):
        Z = sketch.split(3, rng, Z)
    assert sketch.d == 10
    assert sorted(sketch.bins) == list(range(10))


def test_centered_ranks_reward_low_values():
    util = lowdim._centered_ranks(np.array([3.0, 1.0, 2.0]))
    np.testing.assert_allclose(util, [-0.5, 0.5, 0.0])


# ---------------------------------------------------------------------------
# method-defining behaviour
# ---------------------------------------------------------------------------
def test_fixed_embedding_cannot_leave_its_subspace_but_x_rego_can():
    """REMEDA is stuck in one d-dim subspace; X-REGO re-anchors and escapes.

    The optimum (all ones) is not in a random 10-dim subspace of R^32 through
    the origin, so REMEDA's best is bounded below by the residual of projecting
    it there, while chained embeddings keep closing the gap.
    """
    n, d, budget = 32, 10, 6000

    def best(name):
        problem = shifted_sphere(n)
        get_optimizer(name)(
            problem, budget, np.random.default_rng(0), x0=np.zeros(n), sigma0=0.5, dim=d
        )
        return problem.state.current_best.y

    fixed, chained = best("remeda"), best("x_rego")
    assert fixed > 0.5 * (n - d)  # ~ the projection residual, (1 - d/n) * n
    assert chained < 0.1 * fixed


@pytest.mark.parametrize("name", ["rm_es", "mmes"])
def test_low_rank_es_beat_diagonal_cma_on_a_rotated_problem(name):
    import os
    import sys

    sys.path.insert(0, os.path.dirname(__file__))
    from test_large_scale import median_over_seeds

    assert median_over_seeds(name, 64, 12_000) < median_over_seeds("sep_cma_es", 64, 12_000)


def test_guided_es_samples_mostly_along_its_guiding_subspace():
    """With alpha -> 0 every perturbation lies in span(recent steps)."""
    n = 20
    target = np.zeros(n)
    target[0] = 5.0  # a one-direction descent: steps all point along e_0

    class Line(ioh.problem.RealSingleObjective):
        def __init__(self):
            super().__init__("line", n, 1, True, ioh.RealBounds(n, -1e12, 1e12))

        def evaluate(self, x):
            return float(np.sum((np.asarray(x) - target) ** 2))

    def best(alpha):
        problem = Line()
        get_optimizer("guided_es")(
            problem,
            2000,
            np.random.default_rng(0),
            x0=np.zeros(n),
            sigma0=0.05,
            alpha=alpha,
        )
        return problem.state.current_best.y

    # Concentrating samples on the travelled direction helps on such a problem.
    assert best(0.1) < best(1.0)


def test_turbo_and_baxus_improve_on_a_grokking_problem():
    for name in ("turbo", "baxus"):
        problem = GrokkingProblem(SPEC)
        start = problem.objective(problem.initial_theta(seed=0))
        get_optimizer(name)(problem, 600, np.random.default_rng(0))
        assert problem.state.current_best.y < start


@pytest.mark.skipif(optional_dependency("vkd_cma_es") is not None, reason="needs cma")
def test_vkd_cma_respects_the_budget_and_is_reproducible():
    results = []
    for _ in range(2):
        problem = GrokkingProblem(SPEC)
        get_optimizer("vkd_cma_es")(problem, 300, np.random.default_rng(3))
        assert problem.state.evaluations == 300
        results.append(problem.state.current_best.y)
    assert results[0] == pytest.approx(results[1])
