"""Sparse parity: a second *grokking* task, structurally unlike modular arithmetic.

Inputs are ``n_bits`` random signs ``x in {-1, +1}^n``; the label is the parity of
``k`` hidden coordinates, ``prod(x[S]) == -1``.  It is the other standard task in
the grokking literature (Barak et al., 2022; Merrill et al., 2023): a network must
find the ``k`` relevant bits among ``n``, and with a small training set it tends
to memorize first and generalize much later.  Unlike GaaB there is no embedding
and no group structure, so a signature shared by both is a property of grokking
rather than of ``a + b mod p``.

The objective is the shared MLP's ``CE_train + reg * mean(theta**2)``, as for every
other suite.  The relevant subset ``S`` is fixed per spec; an instance picks which
inputs are sampled and which are held out.  :func:`screen` runs the same reference
screen GaaB problems pass through (:mod:`gaab.screening`).
"""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

from gaab import mlp_bench
from gaab.mlp_bench import MLP, SplitData, mlp_dim, name_id

if TYPE_CHECKING:
    from bench_atlas.problems import Problem

__all__ = ["ParitySpec", "generalization_probe", "screen", "to_problem"]


@dataclass(frozen=True)
class ParitySpec:
    """One sparse-parity problem: ``n_bits -> hidden -> 2`` MLP, ``k`` relevant bits."""

    n_bits: int = 12
    k: int = 3
    hidden_dim: int = 10
    activation: str = "relu"
    reg_strength: float = 1e-2
    n_points: int = 1000
    train_frac: float = 0.5
    lb: float = -10.0  # nominal box: IOH/bench-atlas metadata only, never clipped to
    ub: float = 10.0

    def __post_init__(self) -> None:
        if not 1 <= self.k <= self.n_bits:
            raise ValueError("need 1 <= k <= n_bits")

    @property
    def n_variables(self) -> int:
        return mlp_dim(self.n_bits, self.hidden_dim, 2)

    @property
    def name(self) -> str:
        return (
            f"PAR_n{self.n_bits}_k{self.k}_h{self.hidden_dim}_{self.activation}"
            f"_reg{self.reg_strength:g}_m{self.n_points}_tf{self.train_frac:g}"
        )

    @property
    def stable_id(self) -> int:
        return name_id(self.name)

    @property
    def relevant_bits(self) -> tuple[int, ...]:
        rng = np.random.default_rng(zlib.crc32(f"n{self.n_bits}k{self.k}".encode()))
        return tuple(sorted(rng.choice(self.n_bits, self.k, replace=False).tolist()))

    def build(self, instance: int) -> MLP:
        return MLP(
            _dataset(
                self.n_bits,
                self.k,
                self.relevant_bits,
                self.n_points,
                self.train_frac,
                int(instance),
            ),
            hidden_dim=self.hidden_dim,
            n_out=2,
            activation=self.activation,
            task="classification",
            reg_strength=self.reg_strength,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@lru_cache(maxsize=64)
def _dataset(n_bits, k, relevant, n_points, train_frac, instance) -> SplitData:
    rng = np.random.default_rng([instance, n_bits, k, n_points])
    X = rng.choice([-1.0, 1.0], size=(n_points, n_bits))
    y = (np.prod(X[:, list(relevant)], axis=1) < 0).astype(np.int64)
    n_train = int(round(train_frac * n_points))
    return SplitData(X[:n_train], y[:n_train], X[n_train:], y[n_train:])


def screen(spec: ParitySpec, instance: int = 1, settings=None) -> dict[str, Any]:
    """The GaaB reference screen, applied to a parity problem: verdict and timings."""
    from gaab.screening import AdamSettings, adam_trajectory, classify

    settings = settings or AdamSettings()
    mlp = spec.build(instance)
    theta0 = np.clip(mlp.initial_theta(seed=instance, scale=settings.init_scale), spec.lb, spec.ub)
    _, trace = adam_trajectory(mlp, theta0, settings)
    verdict, t_fit, t_gen, ratio = classify(trace, settings)
    last = trace[-1] if trace else {}
    return {
        **spec.to_dict(),
        "name": spec.name,
        "n_variables": spec.n_variables,
        "instance": instance,
        "verdict": verdict,
        "t_fit": t_fit,
        "t_gen": t_gen,
        "delay_ratio": ratio,
        "final_train_accuracy": last.get("train_accuracy", float("nan")),
        "final_test_accuracy": last.get("test_accuracy", float("nan")),
    }


def to_problem(spec: ParitySpec, instance: int = 1, suite_name: str = "parity") -> Problem:
    return mlp_bench.to_problem(spec, instance, suite_name)


def generalization_probe(spec: ParitySpec, instance: int = 1):
    return mlp_bench.generalization_probe(spec, instance)


def save_suite(path: str, screened: list[tuple[ParitySpec, list[int]]]) -> None:
    """Write screened parity problems (spec + the instances that grok) as JSON."""
    import json

    rows = [{**s.to_dict(), "name": s.name, "instances": list(i)} for s, i in screened]
    with open(path, "w") as fh:
        json.dump({"task": "sparse_parity", "specs": rows}, fh, indent=1)


def load_suite(path: str) -> list[tuple[ParitySpec, list[int]]]:
    """Read :func:`save_suite` output back as ``(spec, grokking instances)`` pairs."""
    import json

    with open(path) as fh:
        rows = json.load(fh)["specs"]
    fields = set(ParitySpec.__dataclass_fields__)
    return [
        (ParitySpec(**{k: v for k, v in r.items() if k in fields}), r["instances"]) for r in rows
    ]
