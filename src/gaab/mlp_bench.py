"""Shared machinery for the one-hidden-layer MLP comparison suites.

MNIST-MLP, CORNN, the small tabular classifiers and the teacher-student suite
are all the same object: the weights of an ``n_in -> h -> n_out`` MLP, flattened
as ``[W1, b1, W2, b2]``, scored on a fixed train split.  Only the dataset and the
loss differ:

* classification -- softmax cross-entropy; generalization is test accuracy;
* regression     -- mean squared error; generalization is test R^2.

Every objective adds GaaB's ``reg * mean(theta**2)`` when ``reg_strength > 0``,
so the suites differ in the task, not in how the objective is formed.

A suite only supplies a frozen, picklable *spec* with ``name``, ``n_variables``,
``lb``/``ub`` and ``build(instance) -> MLP``; this module turns it into a
``bench_atlas`` problem, a generalization probe, or a plain objective, rebuilding
the data lazily in each worker (as :mod:`gaab.benchatlas` does for GaaB).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from gaab.model import _act, _act_grad
from gaab.objective import finite

if TYPE_CHECKING:
    from bench_atlas.problems import Problem

TASKS = ("classification", "regression")


def mlp_dim(n_in: int, hidden: int, n_out: int) -> int:
    """Parameter count of an ``n_in -> hidden -> n_out`` MLP with biases."""
    return n_in * hidden + hidden + hidden * n_out + n_out


def name_id(name: str) -> int:
    """Stable integer id of a spec name (identical in every process)."""
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)


def standardize(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


def pca_inputs(X: np.ndarray, n_components: int) -> np.ndarray:
    """Standardized inputs reduced to their top ``n_components`` principal axes.

    Used to tune an MLP's input width (and so its dimension) without changing
    the task; with ``n_components >= X.shape[1]`` the inputs pass through.
    """
    X = standardize(X)
    if n_components >= X.shape[1]:
        return X
    _, _, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    return standardize(X @ Vt[:n_components].T)


@dataclass(frozen=True)
class SplitData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def split(X: np.ndarray, y: np.ndarray, train_frac: float, instance: int) -> SplitData:
    """Shuffle with the instance seed and split; the instance picks the held-out set."""
    perm = np.random.default_rng(int(instance)).permutation(len(X))
    X, y = X[perm], y[perm]
    n_train = int(round(train_frac * len(X)))
    return SplitData(X[:n_train], y[:n_train], X[n_train:], y[n_train:])


@dataclass(frozen=True)
class MLPMetrics:
    objective: float
    train_accuracy: float
    test_accuracy: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


class MLP:
    """A one-hidden-layer MLP objective over a fixed train/test split."""

    def __init__(
        self,
        data: SplitData,
        hidden_dim: int,
        n_out: int,
        activation: str,
        task: str,
        reg_strength: float = 0.0,
    ) -> None:
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {task!r}.")
        self.data = data
        self.n_in = int(data.X_train.shape[1])
        self.hidden_dim = int(hidden_dim)
        self.n_out = int(n_out)
        self.activation = activation
        self.task = task
        self.reg_strength = float(reg_strength)

    @property
    def n_variables(self) -> int:
        return mlp_dim(self.n_in, self.hidden_dim, self.n_out)

    @property
    def chance(self) -> float:
        """Generalization of a trivial predictor: 1/classes, or R^2 = 0."""
        return 1.0 / self.n_out if self.task == "classification" else 0.0

    def unpack(self, theta: np.ndarray):
        d, h, c = self.n_in, self.hidden_dim, self.n_out
        i = 0
        W1 = theta[i : i + d * h].reshape(d, h)
        i += d * h
        b1 = theta[i : i + h]
        i += h
        W2 = theta[i : i + h * c].reshape(h, c)
        i += h * c
        b2 = theta[i : i + c]
        return W1, b1, W2, b2

    def forward(self, X: np.ndarray, theta: np.ndarray):
        W1, b1, W2, b2 = self.unpack(theta)
        pre = X @ W1 + b1
        hid = _act(self.activation, pre)
        return hid @ W2 + b2, pre, hid

    def _reg(self, theta: np.ndarray) -> float:
        return self.reg_strength * float(np.mean(theta**2)) if self.reg_strength else 0.0

    def _data_loss(self, out: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        """Loss and d(loss)/d(out) on one split."""
        n = len(y)
        if self.task == "regression":
            resid = out[:, 0] - y
            return float(np.mean(resid**2)), (2.0 / n * resid)[:, None]
        z = out - out.max(1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        dout = np.exp(logp)
        dout[np.arange(n), y] -= 1.0
        return float(-logp[np.arange(n), y].mean()), dout / n

    def __call__(self, theta: np.ndarray) -> float:
        theta = np.asarray(theta, dtype=float)
        out, _, _ = self.forward(self.data.X_train, theta)
        return self._data_loss(out, self.data.y_train)[0] + self._reg(theta)

    def loss_and_grad(self, theta: np.ndarray) -> tuple[float, np.ndarray]:
        """Training objective and its exact gradient (backprop + regularization)."""
        theta = np.asarray(theta, dtype=float)
        X = self.data.X_train
        out, pre, hid = self.forward(X, theta)
        loss, dout = self._data_loss(out, self.data.y_train)
        _, _, W2, _ = self.unpack(theta)
        dpre = (dout @ W2.T) * _act_grad(self.activation, pre, hid)
        grads = [(X.T @ dpre).ravel(), dpre.sum(0), (hid.T @ dout).ravel(), dout.sum(0)]
        grad = np.concatenate(grads)
        if self.reg_strength:
            loss += self._reg(theta)
            grad = grad + (2.0 * self.reg_strength / theta.size) * theta
        return loss, grad

    def initial_theta(self, seed: int = 0, scale: float = 1.0) -> np.ndarray:
        """Fan-in-scaled Gaussian weights, zero biases (the usual network init)."""
        rng = np.random.default_rng(seed)
        d, h, c = self.n_in, self.hidden_dim, self.n_out
        parts = [
            rng.standard_normal(d * h) / np.sqrt(d),
            np.zeros(h),
            rng.standard_normal(h * c) / np.sqrt(h),
            np.zeros(c),
        ]
        return scale * np.concatenate(parts)

    def init_std(self, scale: float = 1.0) -> np.ndarray:
        """Per-coordinate std of the region of interest (the initialization).

        Weights as :meth:`initial_theta` (``1/sqrt(fan_in)``).  Biases are
        initialized at zero, which would make the region degenerate, so they get
        their layer's weight scale.
        """
        d, h, c = self.n_in, self.hidden_dim, self.n_out
        s1, s2 = 1.0 / np.sqrt(d), 1.0 / np.sqrt(h)
        return scale * np.concatenate(
            [np.full(d * h, s1), np.full(h, s1), np.full(h * c, s2), np.full(c, s2)]
        )

    def metrics(self, theta: np.ndarray) -> MLPMetrics:
        """Objective and train/test score -- the trace the grokking screen reads.

        Scores are accuracies for classification and R^2 for regression.
        """
        theta = np.asarray(theta, dtype=float)
        return MLPMetrics(
            objective=self(theta),
            train_accuracy=self._score(self.data.X_train, self.data.y_train, theta),
            test_accuracy=self.generalization(theta),
        )

    def _score(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
        out, _, _ = self.forward(X, theta)
        if self.task == "classification":
            return float((out.argmax(1) == y).mean())
        return 1.0 - float(np.sum((out[:, 0] - y) ** 2)) / (
            float(np.sum((y - y.mean()) ** 2)) + 1e-12
        )

    def generalization(self, theta: np.ndarray) -> float:
        """Test accuracy (classification) or test R^2 (regression)."""
        if len(self.data.y_test) == 0:
            return float("nan")
        return self._score(self.data.X_test, self.data.y_test, np.asarray(theta, dtype=float))


# --------------------------------------------------------------------------- #
# Picklable adapters: carry only (spec, instance), rebuild the MLP per worker.
# --------------------------------------------------------------------------- #
class LazyMLP:
    def __init__(self, spec: Any, instance: int) -> None:
        self.spec = spec
        self.instance = int(instance)
        self._mlp: MLP | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {"spec": self.spec, "instance": self.instance}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.spec, self.instance, self._mlp = state["spec"], state["instance"], None

    @property
    def mlp(self) -> MLP:
        if self._mlp is None:
            self._mlp = self.spec.build(self.instance)
        return self._mlp


class VecObjective(LazyMLP):
    """``(n, d)`` native-coordinate points -> ``(n,)`` objective values."""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.array([finite(self.mlp(row)) for row in np.asarray(x, dtype=float)])


class GeneralizationProbe(LazyMLP):
    """``(n, d)`` points on ``[0, 1]^d`` -> ``(n,)`` test accuracy or test R^2."""

    def __call__(self, u: np.ndarray) -> np.ndarray:
        s = self.spec
        x = s.lb + np.asarray(u, dtype=float) * (s.ub - s.lb)
        return np.array([self.mlp.generalization(row) for row in x])


def to_problem(spec: Any, instance: int, suite_name: str) -> Problem:
    """Adapt one ``(spec, instance)`` pair to a ``bench_atlas`` problem (box -> [0,1]^d)."""
    from bench_atlas.problems import ProblemId, from_function

    pid = ProblemId(
        suite=suite_name,
        function=int(spec.stable_id),
        instance=int(instance),
        dimension=int(spec.n_variables),
    )
    return from_function(
        VecObjective(spec, instance),
        id=pid,
        lb=spec.lb,
        ub=spec.ub,
        name=f"{spec.name}_i{int(instance)}",
    )


def generalization_probe(spec: Any, instance: int = 1) -> GeneralizationProbe:
    """A picklable ``[0,1]^d -> generalization`` callable, for generalization-AOCC."""
    return GeneralizationProbe(spec, instance)
