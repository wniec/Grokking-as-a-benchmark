"""Dimension matching: put every comparison suite at the same search dimensions.

ELA features, optimizer AOCC and evaluation cost all depend on the dimension, so
a cross-suite comparison is only fair if the suites are compared *at the same
dimensions*.  The comparison is therefore paired: each sampled GaaB problem of
dimension ``d`` gets, in every other suite, one partner whose dimension is as
close to ``d`` as that suite's architecture allows (BBOB: exactly ``d``; an MLP:
within a unit or two, by choosing its input and hidden width).

This module holds the pure helpers: picking a stratified subset of targets, and
choosing an MLP shape that hits a target dimension.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from gaab.mlp_bench import mlp_dim

#: Largest relative dimension mismatch a matched pair may have (checked on build).
DEFAULT_TOLERANCE = 0.03


def stratified_indices(n_items: int, n: int) -> list[int]:
    """``n`` indices spread evenly over ``range(n_items)`` (all of them if ``n >= n_items``)."""
    if n >= n_items:
        return list(range(n_items))
    return list(dict.fromkeys(np.linspace(0, n_items - 1, n).round().astype(int).tolist()))


def best_mlp_shape(
    target: int,
    n_out: int,
    n_in_range: tuple[int, int],
    max_hidden: int = 128,
) -> tuple[int, int]:
    """``(n_in, hidden)`` whose MLP dimension is closest to ``target``.

    Among shapes within ``max(1, 1%)`` of the target, the widest input wins --
    keeping as much of a dataset's native input as possible -- then the closer
    match.  If none is that close, the closest shape wins.
    """
    lo, hi = n_in_range
    slack = max(1, round(0.01 * target))
    best_key, best = None, None
    for hidden in range(1, max_hidden + 1):
        for n_in in range(lo, hi + 1):
            err = abs(mlp_dim(n_in, hidden, n_out) - target)
            key = (0, -n_in, err, hidden) if err <= slack else (1, err, -n_in, hidden)
            if best_key is None or key < best_key:
                best_key, best = key, (n_in, hidden)
    assert best is not None
    return best


def nearest_unused(target: int, dims: Sequence[int], used: set[int], rng) -> int:
    """Index of an unused item whose dimension is nearest ``target`` (random tie-break)."""
    free = [i for i in range(len(dims)) if i not in used]
    if not free:
        raise ValueError("ran out of candidates to match against")
    gap = np.array([abs(dims[i] - target) for i in free])
    closest = [free[j] for j in np.flatnonzero(gap == gap.min())]
    return int(closest[int(rng.integers(len(closest)))])


def relative_deviation(dimension: int, target: int) -> float:
    return abs(dimension - target) / target
