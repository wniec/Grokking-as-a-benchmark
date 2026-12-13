"""Teacher-student regression: fit a network to the outputs of a random twin.

A random *teacher* MLP ``n_in -> h -> 1`` labels Gaussian inputs; the *student*
being optimized has exactly the teacher's architecture.  The task is therefore
*realizable*: the teacher's own weights reach zero training error, so with
``reg_strength = 0`` (the default) the global minimum is known, ``f* = 0``.  No
other suite here has a known optimum: BBOB does, but it is not a network, and
GaaB / MNIST / CORNN / tabular do not.

The teacher is drawn with fan-in scaling, clipped into the student's nominal
box (so the zero-error point lies inside it even where a box is used, as in
bench-atlas), and its output layer is rescaled so the targets
have unit variance on the training inputs (the same scale as CORNN's
standardized targets).  Labels are computed from the final, clipped teacher,
so realizability is exact.  Generalization is test R^2.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from gaab import mlp_bench
from gaab.mlp_bench import MLP, SplitData, mlp_dim, name_id
from gaab.model import _act

if TYPE_CHECKING:
    from bench_atlas.problems import Problem

__all__ = ["TeacherSpec", "default_specs", "generalization_probe", "teacher_theta", "to_problem"]


@dataclass(frozen=True)
class TeacherSpec:
    """One teacher-student problem: student and teacher share this architecture."""

    n_inputs: int = 8
    hidden_dim: int = 16
    activation: str = "tanh"
    n_points: int = 400
    train_frac: float = 0.6
    reg_strength: float = 0.0  # 0 keeps the known optimum f* = 0
    lb: float = -10.0  # nominal box: IOH/bench-atlas metadata only, never clipped to
    ub: float = 10.0

    @property
    def n_variables(self) -> int:
        return mlp_dim(self.n_inputs, self.hidden_dim, 1)

    @property
    def name(self) -> str:
        return (
            f"TS_in{self.n_inputs}_h{self.hidden_dim}_{self.activation}"
            f"_reg{self.reg_strength:g}_tf{self.train_frac:g}"
        )

    @property
    def stable_id(self) -> int:
        return name_id(self.name)

    def build(self, instance: int) -> MLP:
        return MLP(
            _dataset(self, int(instance))[0],
            hidden_dim=self.hidden_dim,
            n_out=1,
            activation=self.activation,
            task="regression",
            reg_strength=self.reg_strength,
        )


def teacher_theta(spec: TeacherSpec, instance: int = 1) -> np.ndarray:
    """The teacher's flat weights: a zero-training-error point of the student."""
    return _dataset(spec, int(instance))[1].copy()


@lru_cache(maxsize=64)
def _dataset(spec: TeacherSpec, instance: int) -> tuple[SplitData, np.ndarray]:
    d, h = spec.n_inputs, spec.hidden_dim
    rng = np.random.default_rng([instance, zlib.crc32(spec.name.encode())])
    X = rng.standard_normal((spec.n_points, d))
    n_train = int(round(spec.train_frac * spec.n_points))

    W1 = rng.standard_normal((d, h)) / np.sqrt(d)
    b1 = 0.1 * rng.standard_normal(h)
    hid = _act(spec.activation, X[:n_train] @ W1 + b1)
    W2 = rng.standard_normal((h, 1))
    b2 = np.zeros(1)
    # Unit output variance on the train inputs, as CORNN standardizes its targets.
    scale = float((hid @ W2).std()) + 1e-12
    W2 /= scale
    b2 -= float((hid @ W2).mean())

    theta = np.clip(np.concatenate([W1.ravel(), b1, W2.ravel(), b2]), spec.lb, spec.ub)
    empty = SplitData(X, np.zeros(len(X)), X[:0], np.zeros(0))
    y = MLP(empty, h, 1, spec.activation, "regression").forward(X, theta)[0][:, 0]
    data = SplitData(X[:n_train], y[:n_train], X[n_train:], y[n_train:])
    return data, theta


def to_problem(spec: TeacherSpec, instance: int = 1, suite_name: str = "teacher") -> Problem:
    return mlp_bench.to_problem(spec, instance, suite_name)


def generalization_probe(spec: TeacherSpec, instance: int = 1):
    return mlp_bench.generalization_probe(spec, instance)


def default_specs() -> list[TeacherSpec]:
    """Input width x hidden width x {relu, tanh}."""
    return [
        TeacherSpec(n_inputs=d, hidden_dim=h, activation=act)
        for d in (4, 8, 16)
        for h in (4, 8, 16)
        for act in ("relu", "tanh")
    ]
