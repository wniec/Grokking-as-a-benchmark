"""Small tabular classifiers: MLP weights on bundled ``sklearn`` datasets.

A second plain-classification NN suite next to MNIST-MLP, on low-dimensional
tabular inputs rather than images: Iris (4 features, 3 classes), Wine (13, 3)
and Breast Cancer (30, 2).  All three ship with scikit-learn, so nothing is
downloaded.  Same objective as every other suite --
``CE_train(theta) + reg * mean(theta**2)`` -- with test accuracy as the
generalization measure.

``n_inputs`` below a dataset's native width keeps its top principal axes; with
``hidden_dim`` it tunes the dimension for the dimension-matched comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from gaab import mlp_bench
from gaab.mlp_bench import MLP, mlp_dim, name_id, pca_inputs, split

if TYPE_CHECKING:
    from bench_atlas.problems import Problem

__all__ = ["DATASETS", "TabularSpec", "default_specs", "generalization_probe", "to_problem"]

#: name -> (sklearn loader, native feature count, class count)
DATASETS: dict[str, tuple[str, int, int]] = {
    "iris": ("load_iris", 4, 3),
    "wine": ("load_wine", 13, 3),
    "breast_cancer": ("load_breast_cancer", 30, 2),
}


@dataclass(frozen=True)
class TabularSpec:
    """One MLP-on-a-tabular-dataset training problem."""

    dataset: str = "wine"
    hidden_dim: int = 8
    activation: str = "relu"
    reg_strength: float = 1e-3
    train_frac: float = 0.6
    n_inputs: int | None = None  # None = all native features
    lb: float = -10.0  # nominal box: IOH/bench-atlas metadata only, never clipped to
    ub: float = 10.0

    def __post_init__(self) -> None:
        if self.dataset not in DATASETS:
            raise ValueError(f"Unknown dataset {self.dataset!r}; choose from {sorted(DATASETS)}.")

    @property
    def n_features(self) -> int:
        native = DATASETS[self.dataset][1]
        return native if self.n_inputs is None else min(int(self.n_inputs), native)

    @property
    def n_classes(self) -> int:
        return DATASETS[self.dataset][2]

    @property
    def n_variables(self) -> int:
        return mlp_dim(self.n_features, self.hidden_dim, self.n_classes)

    @property
    def name(self) -> str:
        pca = "" if self.n_features == DATASETS[self.dataset][1] else f"_in{self.n_features}"
        return (
            f"TAB_{self.dataset}_h{self.hidden_dim}_{self.activation}"
            f"_reg{self.reg_strength:g}_tf{self.train_frac:g}{pca}"
        )

    @property
    def stable_id(self) -> int:
        return name_id(self.name)

    def build(self, instance: int) -> MLP:
        X, y = _load(self.dataset, self.n_features)
        return MLP(
            split(X, y, self.train_frac, instance),
            hidden_dim=self.hidden_dim,
            n_out=self.n_classes,
            activation=self.activation,
            task="classification",
            reg_strength=self.reg_strength,
        )


@lru_cache(maxsize=32)
def _load(dataset: str, n_features: int) -> tuple[np.ndarray, np.ndarray]:
    import sklearn.datasets

    data = getattr(sklearn.datasets, DATASETS[dataset][0])()
    return pca_inputs(np.asarray(data.data, float), n_features), np.asarray(data.target)


def to_problem(spec: TabularSpec, instance: int = 1, suite_name: str = "tabular") -> Problem:
    return mlp_bench.to_problem(spec, instance, suite_name)


def generalization_probe(spec: TabularSpec, instance: int = 1):
    return mlp_bench.generalization_probe(spec, instance)


def default_specs() -> list[TabularSpec]:
    """Every dataset x {relu, tanh} x three widths x three regularization strengths."""
    return [
        TabularSpec(dataset=ds, hidden_dim=h, activation=act, reg_strength=reg)
        for ds in DATASETS
        for h in (4, 8, 16)
        for act in ("relu", "tanh")
        for reg in (1e-4, 1e-3, 1e-2)
    ]
