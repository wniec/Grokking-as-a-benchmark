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

Like :mod:`gaab.benchatlas`, the callables carry only a picklable spec + instance and
rebuild the plain-NumPy objective lazily per worker; the box ``[lb, ub]`` is derived
from the spec at call time (never stored as a separate attribute), so nothing is lost
when sent to a parallel worker.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from bench_atlas.problems import Problem

__all__ = ["MnistSpec", "to_problem", "suite", "default_specs", "generalization_probe"]


@dataclass(frozen=True)
class MnistSpec:
    """One MLP-on-digits training problem (a point in the suite)."""

    hidden_dim: int = 2
    n_classes: int = 10
    reg_strength: float = 1e-3
    train_frac: float = 0.6
    activation: str = "relu"  # "relu" or "tanh" -- the key landscape differentiator
    n_inputs: int = 64
    lb: float = -2.0
    ub: float = 2.0

    @property
    def n_variables(self) -> int:
        h, c, d = self.hidden_dim, self.n_classes, self.n_inputs
        return d * h + h + h * c + c  # W1, b1, W2, b2

    @property
    def name(self) -> str:
        return (
            f"MNIST_c{self.n_classes}_h{self.hidden_dim}_{self.activation}"
            f"_reg{self.reg_strength:g}_tf{self.train_frac:g}"
        )

    @property
    def stable_id(self) -> int:
        digest = hashlib.sha1(self.name.encode()).hexdigest()
        return int(digest[:8], 16)


def _dataset(spec: MnistSpec, instance: int):
    """Standardized digits (first ``n_classes`` classes), split train/test by instance."""
    from sklearn.datasets import load_digits

    data = load_digits()
    X, y = data.data, data.target
    keep = y < spec.n_classes
    X, y = X[keep], y[keep]
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)  # standardize inputs (paper standardizes responses)
    rng = np.random.default_rng(int(instance))
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    n_train = int(round(spec.train_frac * len(X)))
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def _softmax_ce(logits: np.ndarray, y: np.ndarray):
    z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    ce = float(-logp[np.arange(len(y)), y].mean())
    acc = float((logits.argmax(1) == y).mean())
    return ce, acc


class _MnistObjective:
    """Plain-NumPy MLP objective rebuilt lazily per worker (picklable via spec+instance)."""

    def __init__(self, spec: MnistSpec, instance: int) -> None:
        self.spec = spec
        self.instance = int(instance)
        self._data: Any = None

    def __getstate__(self):
        return {"spec": self.spec, "instance": self.instance}

    def __setstate__(self, state):
        self.spec = state["spec"]
        self.instance = state["instance"]
        self._data = None

    def _ensure(self):
        if self._data is None:
            self._data = _dataset(self.spec, self.instance)
        return self._data

    def _unpack(self, theta: np.ndarray):
        s = self.spec
        d, h, c = s.n_inputs, s.hidden_dim, s.n_classes
        i = 0
        W1 = theta[i : i + d * h].reshape(d, h)
        i += d * h
        b1 = theta[i : i + h]
        i += h
        W2 = theta[i : i + h * c].reshape(h, c)
        i += h * c
        b2 = theta[i : i + c]
        return W1, b1, W2, b2

    def _logits(self, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        W1, b1, W2, b2 = self._unpack(theta)
        pre = X @ W1 + b1
        hid = np.maximum(pre, 0.0) if self.spec.activation == "relu" else np.tanh(pre)
        return hid @ W2 + b2

    def __call__(self, theta: np.ndarray) -> float:
        Xtr, ytr, _, _ = self._ensure()
        ce, _ = _softmax_ce(self._logits(Xtr, np.asarray(theta, float)), ytr)
        if self.spec.reg_strength:
            ce += self.spec.reg_strength * float(np.mean(np.asarray(theta, float) ** 2))
        return ce

    def loss_and_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """Training objective and its exact gradient (softmax-CE backprop + reg)."""
        Xtr, ytr, _, _ = self._ensure()
        theta = np.asarray(theta, dtype=float)
        W1, b1, W2, b2 = self._unpack(theta)
        n = len(ytr)
        pre = Xtr @ W1 + b1
        relu = self.spec.activation == "relu"
        hid = np.maximum(pre, 0.0) if relu else np.tanh(pre)
        logits = hid @ W2 + b2
        z = logits - logits.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        ce = float(-np.log(p[np.arange(n), ytr] + 1e-12).mean())
        dlogits = p.copy()
        dlogits[np.arange(n), ytr] -= 1.0
        dlogits /= n
        dW2 = hid.T @ dlogits
        db2 = dlogits.sum(0)
        dhid = dlogits @ W2.T
        dpre = dhid * ((pre > 0.0) if relu else (1.0 - hid * hid))
        dW1 = Xtr.T @ dpre
        db1 = dpre.sum(0)
        grad = np.concatenate([dW1.ravel(), db1, dW2.ravel(), db2])
        if self.spec.reg_strength:
            ce += self.spec.reg_strength * float(np.mean(theta**2))
            grad = grad + (2.0 * self.spec.reg_strength / theta.size) * theta
        return ce, grad

    def test_accuracy(self, theta: np.ndarray) -> float:
        _, _, Xte, yte = self._ensure()
        if len(Xte) == 0:
            return float("nan")
        _, acc = _softmax_ce(self._logits(Xte, np.asarray(theta, float)), yte)
        return acc


class _VecObjective:
    """``(n, d)`` native-coordinate points -> ``(n,)`` objective values."""

    def __init__(self, spec: MnistSpec, instance: int) -> None:
        self.obj = _MnistObjective(spec, instance)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.array([self.obj(row) for row in x], dtype=float)


class _TestAccuracy:
    """``(n, d)`` points on ``[0, 1]^d`` -> ``(n,)`` held-out test accuracy."""

    def __init__(self, spec: MnistSpec, instance: int) -> None:
        self.obj = _MnistObjective(spec, instance)

    def __call__(self, u: np.ndarray) -> np.ndarray:
        s = self.obj.spec
        x = s.lb + np.asarray(u, dtype=float) * (s.ub - s.lb)
        return np.array([self.obj.test_accuracy(row) for row in x], dtype=float)


def to_problem(spec: MnistSpec, instance: int = 1, suite_name: str = "mnist") -> Problem:
    """Adapt one ``(spec, instance)`` pair to a ``bench_atlas`` problem (box -> [0,1]^d)."""
    from bench_atlas.problems import ProblemId, from_function

    pid = ProblemId(
        suite=suite_name,
        function=int(spec.stable_id),
        instance=int(instance),
        dimension=int(spec.n_variables),
    )
    return from_function(
        _VecObjective(spec, instance),
        id=pid,
        lb=spec.lb,
        ub=spec.ub,
        name=f"{spec.name}_i{int(instance)}",
    )


def generalization_probe(spec: MnistSpec, instance: int = 1) -> _TestAccuracy:
    """A picklable ``[0,1]^d -> test accuracy`` callable, for generalization-AOCC."""
    return _TestAccuracy(spec, instance)


def default_specs() -> list[MnistSpec]:
    """A grid spanning classes, width, activation and regularization (~75-235 vars)."""
    specs = []
    for n_classes in (5, 10):
        for hidden_dim in (1, 2, 3):
            for activation in ("relu", "tanh"):
                for reg in (1e-4, 1e-3, 1e-2):
                    specs.append(
                        MnistSpec(
                            hidden_dim=hidden_dim,
                            n_classes=n_classes,
                            activation=activation,
                            reg_strength=reg,
                        )
                    )
    return specs


def suite(specs=None, instances=(1,), suite_name: str = "mnist") -> list[Problem]:
    """Adapt a list of specs (default :func:`default_specs`) to a bench_atlas problem list."""
    specs = default_specs() if specs is None else specs
    return [to_problem(s, i, suite_name) for s in specs for i in instances]
