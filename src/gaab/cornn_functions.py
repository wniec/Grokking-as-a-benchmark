"""A library of 2D benchmark functions used as CORNN regression targets.

Each entry: name -> (domain_lo (2,), domain_hi (2,), f: (n,2)->(n,)).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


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

    add("sphere", -5, 5, lambda X: (X**2).sum(1))
    add("ellipsoid", -5, 5, lambda X: X[:, 0] ** 2 + 100 * X[:, 1] ** 2)
    add("sum_powers", -1, 1, lambda X: np.abs(X[:, 0]) ** 2 + np.abs(X[:, 1]) ** 3)
    add("rotated_ellipse", -5, 5, lambda X: X[:, 0] ** 2 - X[:, 0] * X[:, 1] + X[:, 1] ** 2)
    add("rosenbrock", -2, 2, lambda X: 100 * (X[:, 1] - X[:, 0] ** 2) ** 2 + (1 - X[:, 0]) ** 2)
    add("rastrigin", -5.12, 5.12, lambda X: 20 + (X**2 - 10 * np.cos(2 * pi * X)).sum(1))
    add(
        "ackley",
        -32,
        32,
        lambda X: (
            -20 * np.exp(-0.2 * np.sqrt(0.5 * (X**2).sum(1)))
            - np.exp(0.5 * np.cos(2 * pi * X).sum(1))
            + 20
            + np.e
        ),
    )
    add(
        "griewank",
        -10,
        10,
        lambda X: (X**2).sum(1) / 4000 - np.cos(X[:, 0]) * np.cos(X[:, 1] / np.sqrt(2)) + 1,
    )
    add("schwefel", -500, 500, lambda X: 418.9829 * 2 - (X * np.sin(np.sqrt(np.abs(X)))).sum(1))
    add("levy", -10, 10, lambda X: _levy(X))
    add("michalewicz", 0, pi, lambda X: _michalewicz(X))
    add("styblinski_tang", -5, 5, lambda X: 0.5 * (X**4 - 16 * X**2 + 5 * X).sum(1))
    add(
        "himmelblau",
        -5,
        5,
        lambda X: (X[:, 0] ** 2 + X[:, 1] - 11) ** 2 + (X[:, 0] + X[:, 1] ** 2 - 7) ** 2,
    )
    add(
        "beale",
        -4.5,
        4.5,
        lambda X: (
            (1.5 - X[:, 0] + X[:, 0] * X[:, 1]) ** 2
            + (2.25 - X[:, 0] + X[:, 0] * X[:, 1] ** 2) ** 2
            + (2.625 - X[:, 0] + X[:, 0] * X[:, 1] ** 3) ** 2
        ),
    )
    add(
        "booth",
        -10,
        10,
        lambda X: (X[:, 0] + 2 * X[:, 1] - 7) ** 2 + (2 * X[:, 0] + X[:, 1] - 5) ** 2,
    )
    add("matyas", -10, 10, lambda X: 0.26 * (X**2).sum(1) - 0.48 * X[:, 0] * X[:, 1])
    add(
        "three_hump_camel",
        -5,
        5,
        lambda X: (
            2 * X[:, 0] ** 2
            - 1.05 * X[:, 0] ** 4
            + X[:, 0] ** 6 / 6
            + X[:, 0] * X[:, 1]
            + X[:, 1] ** 2
        ),
    )
    add(
        "six_hump_camel",
        -3,
        3,
        lambda X: (
            (4 - 2.1 * X[:, 0] ** 2 + X[:, 0] ** 4 / 3) * X[:, 0] ** 2
            + X[:, 0] * X[:, 1]
            + (-4 + 4 * X[:, 1] ** 2) * X[:, 1] ** 2
        ),
    )
    add(
        "easom",
        -10,
        10,
        lambda X: (
            -np.cos(X[:, 0])
            * np.cos(X[:, 1])
            * np.exp(-((X[:, 0] - pi) ** 2 + (X[:, 1] - pi) ** 2))
        ),
    )
    add(
        "cross_in_tray",
        -10,
        10,
        lambda X: (
            -0.0001
            * (
                np.abs(
                    np.sin(X[:, 0])
                    * np.sin(X[:, 1])
                    * np.exp(np.abs(100 - np.sqrt((X**2).sum(1)) / pi))
                )
                + 1
            )
            ** 0.1
        ),
    )
    add(
        "eggholder",
        -512,
        512,
        lambda X: (
            -(X[:, 1] + 47) * np.sin(np.sqrt(np.abs(X[:, 0] / 2 + X[:, 1] + 47)))
            - X[:, 0] * np.sin(np.sqrt(np.abs(X[:, 0] - X[:, 1] - 47)))
        ),
    )
    add(
        "holder_table",
        -10,
        10,
        lambda X: (
            -np.abs(
                np.sin(X[:, 0]) * np.cos(X[:, 1]) * np.exp(np.abs(1 - np.sqrt((X**2).sum(1)) / pi))
            )
        ),
    )
    add(
        "schaffer2",
        -50,
        50,
        lambda X: (
            0.5 + (np.sin((X**2).sum(1) ** 0.5) ** 2 - 0.5) / (1 + 0.001 * (X**2).sum(1)) ** 2
        ),
    )
    add(
        "schaffer4",
        -50,
        50,
        lambda X: (
            0.5
            + (np.cos(np.sin(np.abs(X[:, 0] ** 2 - X[:, 1] ** 2))) ** 2 - 0.5)
            / (1 + 0.001 * (X**2).sum(1)) ** 2
        ),
    )
    add(
        "drop_wave",
        -5.12,
        5.12,
        lambda X: -(1 + np.cos(12 * np.sqrt((X**2).sum(1)))) / (0.5 * (X**2).sum(1) + 2),
    )
    add(
        "bohachevsky",
        -10,
        10,
        lambda X: (
            X[:, 0] ** 2
            + 2 * X[:, 1] ** 2
            - 0.3 * np.cos(3 * pi * X[:, 0])
            - 0.4 * np.cos(4 * pi * X[:, 1])
            + 0.7
        ),
    )
    add("goldstein_price", -2, 2, lambda X: _goldstein(X))
    add(
        "mccormick",
        [-1.5, -3],
        [4, 4],
        lambda X: (
            np.sin(X[:, 0] + X[:, 1]) + (X[:, 0] - X[:, 1]) ** 2 - 1.5 * X[:, 0] + 2.5 * X[:, 1] + 1
        ),
    )
    add("branin", [-5, 0], [10, 15], lambda X: _branin(X))
    return R


def _levy(X):
    w = 1 + (X - 1) / 4
    return (
        np.sin(np.pi * w[:, 0]) ** 2
        + (w[:, 0] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:, 0] + 1) ** 2)
        + (w[:, 1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[:, 1]) ** 2)
    )


def _michalewicz(X):
    m = 10
    i = np.array([1, 2])
    return -(np.sin(X) * np.sin(i * X**2 / np.pi) ** (2 * m)).sum(1)


def _goldstein(X):
    x, y = X[:, 0], X[:, 1]
    a = 1 + (x + y + 1) ** 2 * (19 - 14 * x + 3 * x**2 - 14 * y + 6 * x * y + 3 * y**2)
    b = 30 + (2 * x - 3 * y) ** 2 * (18 - 32 * x + 12 * x**2 + 48 * y - 36 * x * y + 27 * y**2)
    return a * b


def _branin(X):
    x, y = X[:, 0], X[:, 1]
    return (
        (y - 5.1 / (4 * np.pi**2) * x**2 + 5 / np.pi * x - 6) ** 2
        + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x)
        + 10
    )


FUNCTIONS = _registry()
