import numpy as np
import pandas as pd
import pytest

from gaab.comparison import (
    ALL_SUITES,
    CONTROL_SUITES,
    GROKKING_TASKS,
    MAIN_SUITES,
    build_comparison,
    entry_objective,
    entry_problem,
)
from gaab.dim_matching import DEFAULT_TOLERANCE, best_mlp_shape, stratified_indices
from gaab.mlp_bench import mlp_dim

pytest.importorskip("sklearn")

ROBUST = "suites/grokking_v1_robust.json"


@pytest.fixture(scope="module")
def entries():
    return build_comparison(ROBUST, 12, ALL_SUITES, sample=8, control_sample=4)


@pytest.mark.parametrize("target", [103, 131, 150, 170, 199, 400])
@pytest.mark.parametrize(
    "n_out,n_in_range", [(1, (2, 2)), (10, (16, 64)), (3, (2, 4)), (1, (4, 16))]
)
def test_best_shape_hits_gaab_range_dimensions(target, n_out, n_in_range):
    # GaaB problems have 103-199 weights; the build refuses anything past the tolerance
    n_in, h = best_mlp_shape(target, n_out, n_in_range)
    assert n_in_range[0] <= n_in <= n_in_range[1]
    assert abs(mlp_dim(n_in, h, n_out) - target) / target <= DEFAULT_TOLERANCE


def test_best_shape_prefers_native_inputs_when_close():
    # 64 inputs, 10 classes: h=2 gives exactly 160, so no PCA reduction is needed
    assert best_mlp_shape(160, 10, (16, 64)) == (64, 2)


def test_stratified_indices_cover_the_range():
    assert stratified_indices(10, 3) == [0, 4, 9]
    assert stratified_indices(3, 10) == [0, 1, 2]


def test_every_suite_matches_the_gaab_dimensions(entries):
    df = pd.DataFrame([e.row() for e in entries])
    gaab_dims = set(df[df.suite == "gaab"].dimension)
    assert len(df[df.suite == "gaab"]) == 12
    for suite in ALL_SUITES:
        sub = df[df.suite == suite]
        k = 12 if suite == "gaab" else 8 if suite in MAIN_SUITES else 4
        # suites drawn from a finite screened pool may leave a GaaB problem unpaired
        pooled = suite in GROKKING_TASKS or suite == "gaab-rejects"
        assert (len(sub) <= k) if pooled else (len(sub) == k), suite
        assert set(sub.target_dim) <= gaab_dims  # paired with real GaaB problems
        assert sub.rel_dev.max() <= 0.03, suite
    # changing only the activation or the labels keeps the dimension exactly
    for suite in ("bbob", "gaab-relu", "gaab-tanh", "gaab-rand"):
        assert (df[df.suite == suite].rel_dev == 0).all()


def test_controls_change_one_thing(entries):
    by = {}
    for e in entries:
        by.setdefault(e.suite, []).append(e)
    gaab = {e.target_dim: e.spec for e in by["gaab"]}
    for e in by["gaab-relu"]:
        assert e.spec.activation == "relu" and e.spec.op == "add"
        assert e.spec.model_config.hidden_dim == gaab[e.target_dim].hidden_dim
    assert all(e.spec.op == "rand" and e.spec.activation == "quad" for e in by["gaab-rand"])
    for suite in ("mnist-quad", "cornn-quad", "tabular-quad", "teacher-quad"):
        assert all(e.spec.activation == "quad" for e in by[suite])
    for suite in ("mnist", "cornn", "tabular", "teacher"):
        assert {e.spec.activation for e in by[suite]} == {"relu", "tanh"}


def test_rejects_are_screening_rejects(entries):
    from gaab.problem import GrokkingSuite

    kept = {s.name for s in GrokkingSuite.load("suites/grokking_v1.json").specs}
    rejects = [e for e in entries if e.suite == "gaab-rejects"]
    assert rejects and all(e.spec.name not in kept for e in rejects)
    assert len({e.spec.name for e in rejects}) == len(rejects)


def test_too_strict_a_tolerance_is_refused():
    with pytest.raises(ValueError, match="miss their dimension"):
        build_comparison(ROBUST, 6, ["gaab", "cornn"], tolerance=0.0)


def test_unknown_suite_is_refused():
    with pytest.raises(ValueError, match="Unknown suites"):
        build_comparison(ROBUST, 4, ["gaab", "imagenet"])


def test_every_differentiable_entry_evaluates(entries):
    rng = np.random.default_rng(0)
    for e in entries:
        if e.family == "bbob":
            continue
        f, lg, gen, chance = entry_objective(e)
        theta = rng.uniform(-0.3, 0.3, e.dimension)
        value, grad = lg(theta)
        assert np.isfinite(value) and grad.shape == (e.dimension,)
        assert float(f(theta)) == pytest.approx(value, rel=1e-9)
        assert 0.0 <= chance < 1.0 and np.isfinite(gen(theta))


def test_controls_are_registered():
    assert set(CONTROL_SUITES) <= set(ALL_SUITES)


def test_entries_become_bench_atlas_problems(entries):
    pytest.importorskip("bench_atlas.problems")
    for e in entries:
        if e.family != "bbob":
            p = entry_problem(e)
            assert p.dimension == e.dimension and p.id.suite == e.suite


def test_grokking_tasks_come_from_screened_pools():
    from gaab.parity_bench import load_suite
    from gaab.problem import GrokkingSuite

    with pytest.warns(UserWarning, match="gaab-mul"):
        entries = build_comparison(
            ROBUST, 48, ["gaab", *GROKKING_TASKS], control_sample=16, tolerance=DEFAULT_TOLERANCE
        )
    by = {}
    for e in entries:
        by.setdefault(e.suite, []).append(e)
    for op in ("sub", "mul"):
        screened = GrokkingSuite.load(f"suites/grokking_v1_robust_{op}.json")
        names = {s.name for s in screened.specs}
        for e in by[f"gaab-{op}"]:
            assert e.spec.op == op and e.spec.name in names
            assert e.instance in screened.instances_for(e.spec)  # an instance that groks
            assert e.rel_dev <= DEFAULT_TOLERANCE
    parity = {s.name: inst for s, inst in load_suite("suites/parity_v1.json")}
    for e in by["parity"]:
        assert e.instance in parity[e.spec.name] and e.rel_dev <= DEFAULT_TOLERANCE
    # mul only groks at 147+ weights: the small GaaB problems stay unpaired
    assert 0 < len(by["gaab-mul"]) < 16 and min(e.dimension for e in by["gaab-mul"]) >= 143


def test_op_variant_prefers_the_paired_problem_itself():
    from gaab.problem import GrokkingSuite

    entries = build_comparison(ROBUST, 16, ["gaab", "gaab-sub"], control_sample=16)
    gaab = {e.target_dim: e.spec for e in entries if e.suite == "gaab"}
    sub = [e for e in entries if e.suite == "gaab-sub"]
    pool = {s.name for s in GrokkingSuite.load("suites/grokking_v1_robust_sub.json").specs}
    twins = {n.replace("_add_", "_sub_") for n in (s.name for s in gaab.values())} & pool
    exact = [e for e in sub if e.spec.name == gaab[e.target_dim].name.replace("_add_", "_sub_")]
    assert twins and len(exact) == len(twins)  # every available twin is used
