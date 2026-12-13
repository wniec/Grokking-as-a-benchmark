"""CORNN-style regression benchmark: MLP weights fitting 2D functions.

A faithful reimplementation of the CORNN suite (Malan & Cleghorn 2022; analysed by
Malan & Mu~noz GECCO '25): optimize the weights of a *one-hidden-layer* MLP with
**10 neurons** that regresses a 2D benchmark function, with **ReLU and Tanh**
activations.  Architecture 2 -> 10 -> 1 gives **41 weights**, exactly the paper's
one-layer instances.  54-ish 2D functions x 2 activations ~ the paper's 108 instances.

This is the *regression* task type, for literature comparability: it lets us place
GaaB (grokking classification) and MNIST-MLP (plain classification) against the
paper's own suite in one ELA space, and to check the paper's claims -- CORNN splits
by activation more than by function, is distinct from BBOB, and has narrow ranges.

Objective: ``MSE_train(theta) [+ reg * mean(theta**2)]`` on standardized targets, so
MSE ~ O(1) and comparable across functions.  Same picklable-spec pattern as the other
suites; the weight box is derived from the spec at call time.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from gaab import mlp_bench
from gaab.cornn_functions import FUNCTIONS
from gaab.mlp_bench import MLP, SplitData, mlp_dim, name_id

if TYPE_CHECKING:
    from bench_atlas.problems import Problem

__all__ = ["CornnSpec", "FUNCTIONS", "to_problem", "suite", "default_specs", "generalization_probe"]


@dataclass(frozen=True)
class CornnSpec:
    """One CORNN regression instance: fit ``function`` with a 2->h->1 MLP."""

    function: str = "sphere"
    activation: str = "tanh"  # the paper's dominant differentiator
    hidden_dim: int = 10
    n_points: int = 400
    train_frac: float = 0.6
    reg_strength: float = 0.0  # faithful CORNN has no reg; set >0 to match GaaB/MNIST
    lb: float = -10.0  # nominal box (IOH/bench-atlas metadata), never clipped to; the
    ub: float = 10.0  # paper sampled [-5,5], we use the init distribution (see landscapes)

    @property
    def n_variables(self) -> int:
        return mlp_dim(2, self.hidden_dim, 1)

    @property
    def name(self) -> str:
        return f"CORNN_{self.function}_{self.activation}_h{self.hidden_dim}"

    @property
    def stable_id(self) -> int:
        return name_id(self.name)

    def build(self, instance: int) -> MLP:
        return MLP(
            _dataset(self.function, self.n_points, self.train_frac, int(instance)),
            hidden_dim=self.hidden_dim,
            n_out=1,
            activation=self.activation,
            task="regression",
            reg_strength=self.reg_strength,
        )


@lru_cache(maxsize=64)
def _dataset(function: str, n_points: int, train_frac: float, instance: int) -> SplitData:
    lo, hi, f = FUNCTIONS[function]
    rng = np.random.default_rng(instance)
    X = lo + rng.random((n_points, 2)) * (hi - lo)
    y = np.asarray(f(X), float)
    y = (y - y.mean()) / (y.std() + 1e-12)  # standardize targets (as the paper does)
    Xs = (X - (lo + hi) / 2) / ((hi - lo) / 2)  # inputs -> [-1,1]^2
    n_tr = int(round(train_frac * n_points))
    return SplitData(Xs[:n_tr], y[:n_tr], Xs[n_tr:], y[n_tr:])


def to_problem(spec: CornnSpec, instance: int = 1, suite_name: str = "cornn") -> Problem:
    return mlp_bench.to_problem(spec, instance, suite_name)


def generalization_probe(spec: CornnSpec, instance: int = 1):
    """``[0,1]^d -> test R^2`` (generalization), higher is better."""
    return mlp_bench.generalization_probe(spec, instance)


def default_specs() -> list[CornnSpec]:
    """Every registered 2D function x {relu, tanh} (~the paper's 108 instances)."""
    return [
        CornnSpec(function=name, activation=act) for name in FUNCTIONS for act in ("relu", "tanh")
    ]


def suite(specs=None, instances=(1,), suite_name: str = "cornn") -> list[Problem]:
    specs = default_specs() if specs is None else specs
    return [to_problem(s, i, suite_name) for s in specs for i in instances]
