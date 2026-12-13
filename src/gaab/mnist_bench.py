"""A non-grokking neural-network training benchmark: MLP weights on MNIST-style digits.

Malan & Mu~noz (GECCO '25, "Why We Should be Benchmarking Evolutionary Algorithms
on Neural Network Training Tasks") argue that NN training tasks occupy a region of
landscape-feature space that artificial suites (BBOB) do not -- high neutrality, weak
global structure, many symmetric optima -- and that the *activation function* (ReLU
vs Tanh) is the dominant landscape differentiator.  Their CORNN suite fits NN weights
to *regression* targets.

This module builds the classification analogue: optimize the weights of a small MLP
classifier on the 8x8 ``sklearn`` digits (a bundled, download-free MNIST stand-in).
The objective matches GaaB's exactly -- ``f(theta) = CE_train(theta) + reg * mean(theta**2)``
-- so GaaB (a *grokking* NN task) and this (a *non-grokking* NN task) differ only in
the task, not the objective formulation.  That lets us ask, in bench-atlas's shared
ELA space, whether GaaB's distinctness from BBOB is just "it is an NN task" (which the
paper already shows) or whether *grokking* is distinct even among NN tasks.

``n_inputs < 64`` projects the digits onto their top principal axes, which tunes the
dimension for the dimension-matched comparison without changing the task.  The MLP
itself, and the bench-atlas adapters, live in :mod:`gaab.mlp_bench`.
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

__all__ = ["MnistSpec", "to_problem", "default_specs", "generalization_probe", "N_FEATURES"]

#: Native input width of the 8x8 digits.
N_FEATURES = 64


@dataclass(frozen=True)
class MnistSpec:
    """One MLP-on-digits training problem (a point in the suite)."""

    hidden_dim: int = 2
    n_classes: int = 10
    reg_strength: float = 1e-3
    train_frac: float = 0.6
    activation: str = "relu"  # "relu" or "tanh" -- the key landscape differentiator
    n_inputs: int = N_FEATURES
    lb: float = -10.0  # nominal box: IOH/bench-atlas metadata only, never clipped to
    ub: float = 10.0

    @property
    def n_variables(self) -> int:
        return mlp_dim(self.n_inputs, self.hidden_dim, self.n_classes)

    @property
    def name(self) -> str:
        pca = "" if self.n_inputs == N_FEATURES else f"_in{self.n_inputs}"
        return (
            f"MNIST_c{self.n_classes}_h{self.hidden_dim}_{self.activation}"
            f"_reg{self.reg_strength:g}_tf{self.train_frac:g}{pca}"
        )

    @property
    def stable_id(self) -> int:
        return name_id(self.name)

    def build(self, instance: int) -> MLP:
        X, y = _digits(self.n_classes, self.n_inputs)
        return MLP(
            split(X, y, self.train_frac, instance),
            hidden_dim=self.hidden_dim,
            n_out=self.n_classes,
            activation=self.activation,
            task="classification",
            reg_strength=self.reg_strength,
        )


@lru_cache(maxsize=16)
def _digits(n_classes: int, n_inputs: int) -> tuple[np.ndarray, np.ndarray]:
    """Standardized digits of the first ``n_classes`` classes, optionally PCA-reduced."""
    from sklearn.datasets import load_digits

    data = load_digits()
    keep = data.target < n_classes
    return pca_inputs(data.data[keep], n_inputs), data.target[keep]


def to_problem(spec: MnistSpec, instance: int = 1, suite_name: str = "mnist") -> Problem:
    return mlp_bench.to_problem(spec, instance, suite_name)


def generalization_probe(spec: MnistSpec, instance: int = 1):
    return mlp_bench.generalization_probe(spec, instance)


def default_specs() -> list[MnistSpec]:
    """A grid spanning classes, width, activation and regularization (~75-235 vars)."""
    return [
        MnistSpec(hidden_dim=h, n_classes=c, activation=act, reg_strength=reg)
        for c in (5, 10)
        for h in (1, 2, 3)
        for act in ("relu", "tanh")
        for reg in (1e-4, 1e-3, 1e-2)
    ]
