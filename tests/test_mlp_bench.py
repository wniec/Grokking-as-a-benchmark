import pickle

import numpy as np
import pytest

from gaab.cornn_bench import CornnSpec
from gaab.data import OPS, make_dataset
from gaab.mlp_bench import LazyMLP, VecObjective, mlp_dim
from gaab.mnist_bench import MnistSpec
from gaab.parity_bench import ParitySpec, load_suite, save_suite, screen
from gaab.screening import AdamSettings
from gaab.tabular_bench import DATASETS, TabularSpec
from gaab.teacher_bench import TeacherSpec, teacher_theta

pytest.importorskip("sklearn")

SPECS = [
    MnistSpec(hidden_dim=2, n_classes=5, n_inputs=12),
    CornnSpec(function="rastrigin", hidden_dim=4),
    TabularSpec(dataset="wine", hidden_dim=3),
    TabularSpec(dataset="iris", hidden_dim=3, n_inputs=3),
    TeacherSpec(n_inputs=4, hidden_dim=3),
    ParitySpec(n_bits=6, hidden_dim=3, n_points=64),
]


def _with(spec, activation):
    return type(spec)(**{**spec.__dict__, "activation": activation})


@pytest.mark.parametrize("activation", ["relu", "tanh", "quad"])
@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_gradient_matches_finite_differences(spec, activation):
    spec = _with(spec, activation)
    mlp = spec.build(1)
    assert mlp.n_variables == spec.n_variables
    theta = np.random.default_rng(0).uniform(-0.5, 0.5, spec.n_variables)
    loss, grad = mlp.loss_and_grad(theta)
    assert loss == pytest.approx(mlp(theta), rel=1e-12)
    eps = 1e-6
    for i in np.random.default_rng(1).choice(spec.n_variables, 8, replace=False):
        e = np.zeros_like(theta)
        e[i] = eps
        fd = (mlp(theta + e) - mlp(theta - e)) / (2 * eps)
        assert grad[i] == pytest.approx(fd, rel=1e-4, abs=1e-7)


def test_existing_mnist_and_cornn_identities_are_unchanged():
    # results CSVs from earlier runs are keyed on these ids
    assert MnistSpec(hidden_dim=1, n_classes=5, reg_strength=1e-4).stable_id == 2344171888
    assert MnistSpec(hidden_dim=1, n_classes=5, activation="tanh", reg_strength=1e-2).stable_id == (
        4005044329
    )
    assert CornnSpec(function="drop_wave").stable_id == 3363773001
    assert CornnSpec(function="branin", activation="relu").stable_id == 894885746


def test_input_reduction_changes_dimension_and_name():
    full, reduced = MnistSpec(), MnistSpec(n_inputs=20)
    assert full.n_variables == mlp_dim(64, 2, 10)
    assert reduced.n_variables == mlp_dim(20, 2, 10)
    assert "_in20" in reduced.name and "_in" not in full.name
    assert reduced.build(1).data.X_train.shape[1] == 20


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_tabular_datasets_load(name):
    spec = TabularSpec(dataset=name)
    mlp = spec.build(1)
    assert mlp.n_out == DATASETS[name][2]
    assert 0.0 <= mlp.generalization(np.zeros(spec.n_variables)) <= 1.0


def test_teacher_is_realizable_and_feasible():
    spec = TeacherSpec(n_inputs=6, hidden_dim=5, activation="tanh")
    theta = teacher_theta(spec, 3)
    assert np.all((theta >= spec.lb) & (theta <= spec.ub))
    mlp = spec.build(3)
    assert mlp(theta) == pytest.approx(0.0, abs=1e-20)
    assert mlp.generalization(theta) == pytest.approx(1.0)
    # targets are on a unit scale, like CORNN's standardized ones
    assert mlp.data.y_train.std() == pytest.approx(1.0, rel=0.05)


def test_instances_change_the_split_not_the_spec():
    a, b = TabularSpec().build(1), TabularSpec().build(2)
    assert a.data.X_train.shape == b.data.X_train.shape
    assert not np.array_equal(a.data.y_train, b.data.y_train)


def test_lazy_objective_pickles_without_its_data():
    spec = SPECS[0]
    fn = VecObjective(spec, 2)
    X = np.random.default_rng(0).uniform(-1, 1, (3, spec.n_variables))
    before = fn(X)
    restored = pickle.loads(pickle.dumps(fn))
    assert isinstance(restored, LazyMLP) and restored._mlp is None
    np.testing.assert_allclose(restored(X), before, rtol=0, atol=0)


def test_random_label_op_is_fixed_and_structureless():
    a, b = make_dataset(p=11, op="rand", seed=1), make_dataset(p=11, op="rand", seed=2)
    table = np.zeros((11, 11), int)
    table[a.train_a, a.train_b] = a.train_y
    table[a.test_a, a.test_b] = a.test_y
    # same table for every instance (only the split changes) ...
    assert np.array_equal(table[b.train_a, b.train_b], b.train_y)
    # ... and it is not addition
    assert not np.array_equal(table, OPS["add"](*np.indices((11, 11)), 11))


def test_parity_labels_are_the_parity_of_the_relevant_bits():
    spec = ParitySpec(n_bits=8, k=3, n_points=200)
    data = spec.build(1).data
    bits = list(spec.relevant_bits)
    assert len(bits) == 3 and spec.relevant_bits == ParitySpec(n_bits=8, k=3).relevant_bits
    expected = (np.prod(data.X_train[:, bits], axis=1) < 0).astype(int)
    assert np.array_equal(data.y_train, expected)


def test_parity_screen_and_suite_round_trip(tmp_path):
    spec = ParitySpec(n_bits=6, hidden_dim=3, n_points=40)
    row = screen(spec, 1, AdamSettings(steps=40, eval_every=10))
    assert row["name"] == spec.name and row["verdict"] in (
        "grokking",
        "early_generalization",
        "no_generalization",
        "no_memorization",
        "divergence",
    )
    path = tmp_path / "parity.json"
    save_suite(str(path), [(spec, [1, 3])])
    assert load_suite(str(path)) == [(spec, [1, 3])]
