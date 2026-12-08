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

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

if TYPE_CHECKING:
    from bench_atlas.problems import Problem

__all__ = ["CornnSpec", "FUNCTIONS", "to_problem", "suite", "default_specs",
           "generalization_probe"]


# --------------------------------------------------------------------------- #
# A library of 2D benchmark functions used as regression targets.
# Each entry: name -> (domain_lo (2,), domain_hi (2,), f: (n,2)->(n,)).
# --------------------------------------------------------------------------- #
def _box(lo, hi):
    return np.array([lo, lo], float), np.array([hi, hi], float)


def _registry() -> dict[str, tuple[np.ndarray, np.ndarray, Callable]]:
    pi = np.pi
    R: dict[str, tuple] = {}

    def add(name, lo, hi, f):
        if np.isscalar(lo):
            lo, hi = _box(lo, hi)
        R[name] = (np.asarray(lo, float), np.asarray(hi, float), f)

    def c(X):  # columns
        return X[:, 0], X[:, 1]

    add("sphere", -5, 5, lambda X: (X ** 2).sum(1))
    add("ellipsoid", -5, 5, lambda X: X[:, 0] ** 2 + 100 * X[:, 1] ** 2)
    add("sum_powers", -1, 1, lambda X: np.abs(X[:, 0]) ** 2 + np.abs(X[:, 1]) ** 3)
    add("rotated_ellipse", -5, 5, lambda X: X[:, 0] ** 2 - X[:, 0] * X[:, 1] + X[:, 1] ** 2)
    add("rosenbrock", -2, 2, lambda X: 100 * (X[:, 1] - X[:, 0] ** 2) ** 2 + (1 - X[:, 0]) ** 2)
    add("rastrigin", -5.12, 5.12, lambda X: 20 + (X ** 2 - 10 * np.cos(2 * pi * X)).sum(1))
    add("ackley", -32, 32, lambda X: (-20 * np.exp(-0.2 * np.sqrt(0.5 * (X ** 2).sum(1)))
                                      - np.exp(0.5 * np.cos(2 * pi * X).sum(1)) + 20 + np.e))
    add("griewank", -10, 10, lambda X: ((X ** 2).sum(1) / 4000
                                        - np.cos(X[:, 0]) * np.cos(X[:, 1] / np.sqrt(2)) + 1))
    add("schwefel", -500, 500, lambda X: 418.9829 * 2 - (X * np.sin(np.sqrt(np.abs(X)))).sum(1))
    add("levy", -10, 10, lambda X: _levy(X))
    add("michalewicz", 0, pi, lambda X: _michalewicz(X))
    add("styblinski_tang", -5, 5, lambda X: 0.5 * (X ** 4 - 16 * X ** 2 + 5 * X).sum(1))
    add("himmelblau", -5, 5, lambda X: (X[:, 0] ** 2 + X[:, 1] - 11) ** 2
        + (X[:, 0] + X[:, 1] ** 2 - 7) ** 2)
    add("beale", -4.5, 4.5, lambda X: ((1.5 - X[:, 0] + X[:, 0] * X[:, 1]) ** 2
        + (2.25 - X[:, 0] + X[:, 0] * X[:, 1] ** 2) ** 2
        + (2.625 - X[:, 0] + X[:, 0] * X[:, 1] ** 3) ** 2))
    add("booth", -10, 10, lambda X: (X[:, 0] + 2 * X[:, 1] - 7) ** 2
        + (2 * X[:, 0] + X[:, 1] - 5) ** 2)
    add("matyas", -10, 10, lambda X: 0.26 * (X ** 2).sum(1) - 0.48 * X[:, 0] * X[:, 1])
    add("three_hump_camel", -5, 5, lambda X: (2 * X[:, 0] ** 2 - 1.05 * X[:, 0] ** 4
        + X[:, 0] ** 6 / 6 + X[:, 0] * X[:, 1] + X[:, 1] ** 2))
    add("six_hump_camel", -3, 3, lambda X: ((4 - 2.1 * X[:, 0] ** 2 + X[:, 0] ** 4 / 3) * X[:, 0] ** 2
        + X[:, 0] * X[:, 1] + (-4 + 4 * X[:, 1] ** 2) * X[:, 1] ** 2))
    add("easom", -10, 10, lambda X: -np.cos(X[:, 0]) * np.cos(X[:, 1])
        * np.exp(-((X[:, 0] - pi) ** 2 + (X[:, 1] - pi) ** 2)))
    add("cross_in_tray", -10, 10, lambda X: -0.0001 * (np.abs(
        np.sin(X[:, 0]) * np.sin(X[:, 1]) * np.exp(np.abs(
            100 - np.sqrt((X ** 2).sum(1)) / pi))) + 1) ** 0.1)
    add("eggholder", -512, 512, lambda X: (-(X[:, 1] + 47) * np.sin(np.sqrt(np.abs(
        X[:, 0] / 2 + X[:, 1] + 47))) - X[:, 0] * np.sin(np.sqrt(np.abs(
            X[:, 0] - X[:, 1] - 47)))))
    add("holder_table", -10, 10, lambda X: -np.abs(np.sin(X[:, 0]) * np.cos(X[:, 1])
        * np.exp(np.abs(1 - np.sqrt((X ** 2).sum(1)) / pi))))
    add("schaffer2", -50, 50, lambda X: 0.5 + (np.sin((X ** 2).sum(1) ** 0.5) ** 2 - 0.5)
        / (1 + 0.001 * (X ** 2).sum(1)) ** 2)
    add("schaffer4", -50, 50, lambda X: 0.5 + (np.cos(np.sin(np.abs(
        X[:, 0] ** 2 - X[:, 1] ** 2))) ** 2 - 0.5) / (1 + 0.001 * (X ** 2).sum(1)) ** 2)
    add("drop_wave", -5.12, 5.12, lambda X: -(1 + np.cos(12 * np.sqrt((X ** 2).sum(1))))
        / (0.5 * (X ** 2).sum(1) + 2))
    add("bohachevsky", -10, 10, lambda X: (X[:, 0] ** 2 + 2 * X[:, 1] ** 2
        - 0.3 * np.cos(3 * pi * X[:, 0]) - 0.4 * np.cos(4 * pi * X[:, 1]) + 0.7))
    add("goldstein_price", -2, 2, lambda X: _goldstein(X))
    add("mccormick", [-1.5, -3], [4, 4], lambda X: (np.sin(X[:, 0] + X[:, 1])
        + (X[:, 0] - X[:, 1]) ** 2 - 1.5 * X[:, 0] + 2.5 * X[:, 1] + 1))
    add("branin", [-5, 0], [10, 15], lambda X: _branin(X))
    return R


def _levy(X):
    w = 1 + (X - 1) / 4
    return (np.sin(np.pi * w[:, 0]) ** 2
            + (w[:, 0] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:, 0] + 1) ** 2)
            + (w[:, 1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[:, 1]) ** 2))


def _michalewicz(X):
    m = 10
    i = np.array([1, 2])
    return -(np.sin(X) * np.sin(i * X ** 2 / np.pi) ** (2 * m)).sum(1)


def _goldstein(X):
    x, y = X[:, 0], X[:, 1]
    a = 1 + (x + y + 1) ** 2 * (19 - 14 * x + 3 * x ** 2 - 14 * y + 6 * x * y + 3 * y ** 2)
    b = 30 + (2 * x - 3 * y) ** 2 * (18 - 32 * x + 12 * x ** 2 + 48 * y - 36 * x * y + 27 * y ** 2)
    return a * b


def _branin(X):
    x, y = X[:, 0], X[:, 1]
    return ((y - 5.1 / (4 * np.pi ** 2) * x ** 2 + 5 / np.pi * x - 6) ** 2
            + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x) + 10)


FUNCTIONS = _registry()


# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CornnSpec:
    """One CORNN regression instance: fit ``function`` with a 2->h->1 MLP."""

    function: str = "sphere"
    activation: str = "tanh"  # the paper's dominant differentiator
    hidden_dim: int = 10
    n_points: int = 400
    train_frac: float = 0.6
    reg_strength: float = 0.0  # faithful CORNN has no reg; set >0 to match GaaB/MNIST
    lb: float = -2.0           # weight box; paper used [-5,5] -- kept at [-2,2] for
    ub: float = 2.0            # a confound-free cross-suite ELA comparison

    @property
    def n_variables(self) -> int:
        return 2 * self.hidden_dim + self.hidden_dim + self.hidden_dim + 1  # 2->h->1

    @property
    def name(self) -> str:
        return f"CORNN_{self.function}_{self.activation}_h{self.hidden_dim}"

    @property
    def stable_id(self) -> int:
        return int(hashlib.sha1(self.name.encode()).hexdigest()[:8], 16)


def _dataset(spec: CornnSpec, instance: int):
    lo, hi, f = FUNCTIONS[spec.function]
    rng = np.random.default_rng(int(instance))
    X = lo + rng.random((spec.n_points, 2)) * (hi - lo)
    y = np.asarray(f(X), float)
    y = (y - y.mean()) / (y.std() + 1e-12)       # standardize targets (as the paper does)
    Xs = (X - (lo + hi) / 2) / ((hi - lo) / 2)   # inputs -> [-1,1]^2
    n_tr = int(round(spec.train_frac * spec.n_points))
    return Xs[:n_tr], y[:n_tr], Xs[n_tr:], y[n_tr:]


class _CornnObjective:
    def __init__(self, spec: CornnSpec, instance: int) -> None:
        self.spec = spec
        self.instance = int(instance)
        self._data: Any = None

    def __getstate__(self):
        return {"spec": self.spec, "instance": self.instance}

    def __setstate__(self, state):
        self.spec, self.instance, self._data = state["spec"], state["instance"], None

    def _ensure(self):
        if self._data is None:
            self._data = _dataset(self.spec, self.instance)
        return self._data

    def _unpack(self, theta):
        h = self.spec.hidden_dim
        i = 0
        W1 = theta[i:i + 2 * h].reshape(2, h); i += 2 * h
        b1 = theta[i:i + h]; i += h
        W2 = theta[i:i + h].reshape(h, 1); i += h
        b2 = theta[i:i + 1]
        return W1, b1, W2, b2

    def _pred(self, X, theta):
        W1, b1, W2, b2 = self._unpack(theta)
        pre = X @ W1 + b1
        hid = np.maximum(pre, 0.0) if self.spec.activation == "relu" else np.tanh(pre)
        return (hid @ W2 + b2).ravel(), pre, hid

    def __call__(self, theta) -> float:
        Xtr, ytr, _, _ = self._ensure()
        pred, _, _ = self._pred(Xtr, np.asarray(theta, float))
        mse = float(np.mean((pred - ytr) ** 2))
        if self.spec.reg_strength:
            mse += self.spec.reg_strength * float(np.mean(np.asarray(theta, float) ** 2))
        return mse

    def loss_and_grad(self, theta):
        Xtr, ytr, _, _ = self._ensure()
        theta = np.asarray(theta, float)
        W1, b1, W2, b2 = self._unpack(theta)
        pred, pre, hid = self._pred(Xtr, theta)
        n = len(ytr)
        resid = pred - ytr
        mse = float(np.mean(resid ** 2))
        dpred = (2.0 / n * resid)[:, None]        # (n,1)
        dW2 = hid.T @ dpred                        # (h,1)
        db2 = dpred.sum(0)
        dhid = dpred @ W2.T                        # (n,h)
        relu = self.spec.activation == "relu"
        dpre = dhid * ((pre > 0.0) if relu else (1.0 - hid * hid))
        dW1 = Xtr.T @ dpre                         # (2,h)
        db1 = dpre.sum(0)
        grad = np.concatenate([dW1.ravel(), db1, dW2.ravel(), db2])
        if self.spec.reg_strength:
            mse += self.spec.reg_strength * float(np.mean(theta ** 2))
            grad = grad + (2.0 * self.spec.reg_strength / theta.size) * theta
        return mse, grad

    def test_r2(self, theta) -> float:
        _, _, Xte, yte = self._ensure()
        if len(Xte) == 0:
            return float("nan")
        pred, _, _ = self._pred(Xte, np.asarray(theta, float))
        ss_res = float(np.sum((pred - yte) ** 2))
        ss_tot = float(np.sum((yte - yte.mean()) ** 2)) + 1e-12
        return 1.0 - ss_res / ss_tot


class _VecObjective:
    def __init__(self, spec, instance):
        self.obj = _CornnObjective(spec, instance)

    def __call__(self, x):
        x = np.asarray(x, float)
        return np.array([self.obj(row) for row in x], float)


class _TestR2:
    """``(n, d)`` points on ``[0,1]^d`` -> test R^2 (generalization), higher better."""

    def __init__(self, spec, instance):
        self.obj = _CornnObjective(spec, instance)

    def __call__(self, u):
        s = self.obj.spec
        x = s.lb + np.asarray(u, float) * (s.ub - s.lb)
        return np.array([self.obj.test_r2(row) for row in x], float)


def to_problem(spec: CornnSpec, instance: int = 1, suite_name: str = "cornn") -> "Problem":
    from bench_atlas.problems import ProblemId, from_function

    pid = ProblemId(suite=suite_name, function=int(spec.stable_id),
                    instance=int(instance), dimension=int(spec.n_variables))
    return from_function(_VecObjective(spec, instance), id=pid,
                         lb=spec.lb, ub=spec.ub, name=f"{spec.name}_i{int(instance)}")


def generalization_probe(spec: CornnSpec, instance: int = 1) -> _TestR2:
    return _TestR2(spec, instance)


def default_specs() -> list[CornnSpec]:
    """Every registered 2D function x {relu, tanh} (~the paper's 108 instances)."""
    return [CornnSpec(function=name, activation=act)
            for name in FUNCTIONS for act in ("relu", "tanh")]


def suite(specs=None, instances=(1,), suite_name: str = "cornn") -> list["Problem"]:
    specs = default_specs() if specs is None else specs
    return [to_problem(s, i, suite_name) for s in specs for i in instances]
