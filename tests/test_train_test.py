"""Gradient features, shared design, train/test landscapes, regions of interest, BBOB panel,
and the unconstrained GaaB problem."""

from __future__ import annotations

import numpy as np
import pytest

from gaab.comparison import build_comparison
from gaab.comparison.entry import Entry
from gaab.comparison.landscapes import landscapes, measure, shared_design
from gaab.gradfeat import fd_gradients, gradient_features, train_test_alignment
from gaab.screening import AdamSettings, adam_trajectory

SUITE = "suites/grokking_v1_robust.json"


def _sample(n=400, d=6, seed=0):
    return np.random.default_rng(seed).random((n, d))


@pytest.mark.parametrize("region", ["init", "uniform"])
def test_linear_function_scores_one_whatever_the_dimension_and_region(region):
    from gaab.comparison.landscapes import Landscape

    for d in (3, 40):
        a = np.random.default_rng(1).normal(size=d)
        scale = np.random.default_rng(2).uniform(0.1, 3.0, d)  # per-coordinate region widths
        land = Landscape(lambda x, a=a: (float(x @ a), a), scale, region=region)
        C = land.coordinates(np.random.default_rng(d).random((4000, d)))
        X = land.to_native(C)
        y = X @ a
        f = gradient_features(C, y, np.tile(a, (len(X), 1)), scale)
        # exact for the population sd; a sample of 4000 is within a few percent
        assert abs(f["grad.log_rel_q50"]) < 0.03
        assert f["grad.nn_cos"] == pytest.approx(1.0)
        assert f["grad.flat_frac"] == 0.0


def test_sphere_points_downhill_to_the_best_point_noise_does_not():
    U = _sample()
    X = U - 0.5
    sphere = gradient_features(U, (X**2).sum(1), 2 * X)
    rng = np.random.default_rng(3)
    noise = gradient_features(U, rng.normal(size=len(U)), rng.normal(size=U.shape))
    assert sphere["grad.best_cos"] > 0.8 and sphere["grad.best_cos_pos"] > 0.95
    assert abs(noise["grad.best_cos"]) < 0.1 and abs(noise["grad.nn_cos"]) < 0.1


def test_alignment_of_identical_and_opposite_landscapes():
    U = _sample()
    y, G = (U**2).sum(1), 2 * U
    same = train_test_alignment(y, y, G, G)
    flip = train_test_alignment(y, -y, G, -G)
    assert same["tt.spearman_f"] == pytest.approx(1.0)
    assert same["tt.grad_cos_mean"] == pytest.approx(1.0)
    assert flip["tt.grad_cos_neg_frac"] == 1.0


def test_fd_gradients_match_an_analytic_gradient():
    X = _sample(5, 4)
    G = fd_gradients(lambda x: float((x**3).sum()), X, 1.0)
    assert np.allclose(G, 3 * X**2, atol=1e-6)


def test_shared_design_depends_only_on_dimension_and_replicate():
    a, b = shared_design(7, 64, 0), shared_design(7, 64, 0)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, shared_design(7, 64, 1))
    assert a.min() >= 0 and a.max() <= 1


@pytest.mark.parametrize("suite", ["gaab", "mnist", "cornn"])
def test_test_landscape_has_exact_gradients_and_differs_from_train(suite):
    e = next(x for x in build_comparison(SUITE, 2, suites=[suite]) if x.suite == suite)
    lands = landscapes(e)
    assert set(lands) == {"train", "test"}
    x = lands["train"].to_native(np.random.default_rng(0).standard_normal(e.dimension))
    f_test, g_test = lands["test"].f_and_grad(x)
    fd = fd_gradients(lambda z: lands["test"].f_and_grad(z)[0], x[None], 1.0)[0]
    assert np.allclose(g_test, fd, rtol=1e-4, atol=1e-6)
    assert f_test != pytest.approx(lands["train"].f_and_grad(x)[0])


def test_nn_regions_are_the_init_distribution_and_bbob_keeps_its_box():
    entries = build_comparison(SUITE, 2, suites=["gaab", "mnist", "gaab-rand", "bbob"])
    for e in entries:
        land = landscapes(e, alpha=2.0)["train"]
        if e.spec is None:
            assert land.region == "uniform"
            assert np.allclose(land.scale, 10 / np.sqrt(12))  # uniform on [-5, 5]
        else:
            assert land.region == "init" and (e.spec.lb, e.spec.ub) == (-10.0, 10.0)
            assert np.allclose(land.scale, 2.0 * landscapes(e, alpha=1.0)["train"].scale)
    U = shared_design(entries[0].dimension, 4000, 0)
    gaab = landscapes(entries[0])["train"]
    X = gaab.to_native(gaab.coordinates(U))
    assert np.allclose(X.std(0), gaab.scale, rtol=0.1)  # the init distribution's spread


def test_nominal_box_override_still_validates():
    entries = build_comparison(SUITE, 2, suites=["gaab", "mnist", "bbob"], box=5.0)
    assert all((e.spec.lb, e.spec.ub) == (-5.0, 5.0) for e in entries if e.spec is not None)
    with pytest.raises(ValueError):
        build_comparison(SUITE, 2, suites=["gaab"], box=0.0)


def test_bbob_instances_puts_all_24_functions_at_every_dimension():
    default = build_comparison(SUITE, 3, suites=["gaab", "bbob"])
    many = build_comparison(SUITE, 3, suites=["gaab", "bbob"], bbob_instances=2)
    gaab_dims = sorted(e.dimension for e in default if e.suite == "gaab")
    assert sum(e.suite == "bbob" for e in default) == len(gaab_dims)
    bbob = [e for e in many if e.suite == "bbob"]
    assert len(bbob) == 24 * 2 * len(gaab_dims)
    assert {(e.fid, e.instance) for e in bbob if e.dimension == gaab_dims[0]} == {
        (f, i) for f in range(1, 25) for i in (1, 2)
    }


def test_measure_returns_train_test_and_alignment_rows():
    e = next(x for x in build_comparison(SUITE, 1, suites=["gaab"]))
    rows = measure((e, 0, 3, 42, (), 0.5))
    assert [r["landscape"] for r in rows] == ["train", "test", "alignment"]
    assert rows[0]["region"] == "init" and rows[0]["roi_scale"] == 0.5
    assert "grad.nn_cos" in rows[0] and "tt.grad_cos_mean" in rows[2]
    bb = measure((Entry("bbob", "bbob", 5, fid=1), 0, 20, 42, ()))
    assert [r["landscape"] for r in bb] == ["train"]
    assert bb[0]["grad.best_cos"] > 0.8  # the sphere has global structure


def test_reference_adam_box_clips_and_records_max_abs():
    from gaab.problem import GrokkingProblem, GrokkingSuite

    spec = GrokkingSuite.load(SUITE).specs[0]
    obj = GrokkingProblem(spec, instance=1, track_history=False).objective
    theta0 = obj.initial_theta(seed=1) * 3.0
    s = AdamSettings(steps=50, eval_every=10)
    free, trace = adam_trajectory(obj, theta0, s)
    boxed, btrace = adam_trajectory(obj, theta0, AdamSettings(steps=50, eval_every=10, box=0.5))
    assert np.abs(boxed).max() <= 0.5 and np.abs(free).max() > 0.5
    assert trace[-1]["max_abs"] == pytest.approx(np.abs(free).max())
    assert btrace[-1]["max_abs"] <= 0.5


# --------------------------------------------------------------------------- #
# The unconstrained GaaB problem
# --------------------------------------------------------------------------- #
def _gaab_problem():
    from gaab.problem import GrokkingProblem, GrokkingSuite

    spec = GrokkingSuite.load(SUITE).specs[0]
    return GrokkingProblem(spec, instance=1, track_history=False)


def test_shipped_suites_carry_the_nominal_box():
    from gaab.problem import GrokkingSuite

    for path in (SUITE, "suites/grokking_v1.json"):
        assert {(s.lb, s.ub) for s in GrokkingSuite.load(path).specs} == {(-10.0, 10.0)}


def test_budget_wrapper_does_not_clip_an_unconstrained_problem():
    from gaab.optimizers.base import _BudgetedProblem

    problem = _gaab_problem()
    assert problem.unconstrained
    f = _BudgetedProblem(problem, 10)
    assert np.all(np.isinf(f.lb)) and np.all(np.isinf(f.ub))
    x = np.full(problem.n_variables, 25.0)  # far outside the nominal +-10 box
    f(x)
    assert np.array_equal(f.best_x, x)
    assert np.allclose(f.region_std, problem.init_std())
    assert np.allclose(f.span, 6 * problem.init_std())


def test_region_draws_follow_the_init_distribution():
    from gaab.optimizers.base import initial_point, sample_region

    problem = _gaab_problem()
    rng = np.random.default_rng(0)
    draws = np.array([sample_region(problem, rng) for _ in range(3000)])
    assert np.allclose(draws.std(0), problem.init_std(), rtol=0.1)
    assert np.abs(initial_point(problem, rng, "uniform")).max() < 10  # not uniform on +-10


def test_overflow_is_a_large_finite_value():
    from gaab.objective import NONFINITE_VALUE

    problem = _gaab_problem()
    y = problem(np.full(problem.n_variables, 1e120).tolist())
    assert y == NONFINITE_VALUE


def test_bounded_problems_keep_their_box():
    import ioh

    from gaab.optimizers.base import _BudgetedProblem

    bbob = ioh.get_problem(1, 1, 5, ioh.ProblemClass.BBOB)
    f = _BudgetedProblem(bbob, 5)
    f(np.full(5, 50.0))
    assert np.all(f.best_x == 5.0)


@pytest.mark.parametrize(
    "name", ["random_search", "pso", "de", "cma_es", "ng_cma", "pycma_es", "adam"]
)
def test_solvers_search_beyond_the_nominal_box(name):
    from gaab.optimizers import OPTIMIZERS

    problem = _gaab_problem()
    x0 = np.full(problem.n_variables, 12.0)  # start outside the nominal box
    if name.startswith("ng_"):
        pytest.importorskip("nevergrad")
    if name == "pycma_es":
        pytest.importorskip("cma")
    best = OPTIMIZERS[name](problem, 60, np.random.default_rng(0), x0=x0)
    assert np.all(np.isfinite(best))
    assert np.abs(best).max() > 10.0 or name == "random_search"
