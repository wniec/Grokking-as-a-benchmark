"""Per-suite partner builders: one problem per GaaB target, at its dimension."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import replace

import numpy as np

from gaab.comparison.entry import Entry
from gaab.dim_matching import best_mlp_shape, nearest_unused, relative_deviation

_ACTS = ("relu", "tanh")


def _pick(suite, d, dims, used, rng, tolerance, preferred=None):
    """Index of the pool item to pair with GaaB dimension ``d``, or None.

    A finite pool of screened problems may have nothing near ``d``; then the GaaB
    problem goes unpaired for this suite rather than paired at the wrong dimension.
    """
    k = preferred if preferred is not None and preferred not in used else None
    if k is None:
        k = nearest_unused(d, dims, used, rng)
    if relative_deviation(dims[k], d) > tolerance:
        return None
    used.add(k)
    return k


def _warn_unpaired(suite, n_targets, out):
    if len(out) < n_targets:
        warnings.warn(
            f"{suite}: {n_targets - len(out)} of {n_targets} GaaB problems have no screened "
            "partner within the dimension tolerance and are left unpaired",
            stacklevel=3,
        )
    return out


_REGS = (1e-4, 1e-3, 1e-2)


def _gaab_variant(suite, targets, **change):
    return [Entry(suite, "gaab", d, replace(s, **change), i) for d, s, i in targets]


def _rejects(targets, reference_suite, tolerance):
    from gaab.problem import GrokkingSuite
    from gaab.suite import candidate_specs

    reference = GrokkingSuite.load(reference_suite).specs
    kept = {s.name for s in reference}
    # The default grid can be wider than the one the reference was screened from;
    # a candidate at a reg_strength the reference never kept may be unscreened.
    regs = {s.reg_strength for s in reference}
    pool = [s for s in candidate_specs("default") if s.name not in kept and s.reg_strength in regs]
    pool.sort(key=lambda s: s.name)
    dims, used, rng = [s.n_variables for s in pool], set(), np.random.default_rng(0)
    out = []
    for d, _, _ in targets:
        k = _pick("gaab-rejects", d, dims, used, rng, tolerance)
        if k is not None:
            out.append(Entry("gaab-rejects", "gaab", d, pool[k], 1))
    return _warn_unpaired("gaab-rejects", len(targets), out)


def _mnist(suite, targets, acts):
    from gaab.mnist_bench import N_FEATURES, MnistSpec

    combos = list(itertools.product(_REGS, (5, 10), acts))  # activation varies fastest
    out = []
    for i, (d, _, _) in enumerate(targets):
        reg, c, act = combos[i % len(combos)]
        n_in, h = best_mlp_shape(d, c, (16, N_FEATURES))
        spec = MnistSpec(hidden_dim=h, n_classes=c, activation=act, reg_strength=reg, n_inputs=n_in)
        out.append(Entry(suite, "mnist", d, spec))
    return out


def _cornn(suite, targets, acts):
    from gaab.cornn_bench import FUNCTIONS, CornnSpec

    functions = [sorted(FUNCTIONS)[j] for j in np.random.default_rng(0).permutation(len(FUNCTIONS))]
    combos = list(itertools.product(functions, acts))
    out = []
    for i, (d, _, _) in enumerate(targets):
        fn, act = combos[i % len(combos)]
        _, h = best_mlp_shape(d, 1, (2, 2))
        out.append(Entry(suite, "cornn", d, CornnSpec(function=fn, activation=act, hidden_dim=h)))
    return out


def _tabular(suite, targets, acts):
    from gaab.tabular_bench import DATASETS, TabularSpec

    combos = list(itertools.product(_REGS, sorted(DATASETS), acts))
    out = []
    for i, (d, _, _) in enumerate(targets):
        reg, ds, act = combos[i % len(combos)]
        native, n_out = DATASETS[ds][1], DATASETS[ds][2]
        n_in, h = best_mlp_shape(d, n_out, (max(2, native // 2), native))
        spec = TabularSpec(
            dataset=ds, hidden_dim=h, activation=act, reg_strength=reg, n_inputs=n_in
        )
        out.append(Entry(suite, "tabular", d, spec))
    return out


def _teacher(suite, targets, acts):
    from gaab.teacher_bench import TeacherSpec

    out = []
    for i, (d, _, _) in enumerate(targets):
        n_in, h = best_mlp_shape(d, 1, (4, 16))
        spec = TeacherSpec(n_inputs=n_in, hidden_dim=h, activation=acts[i % len(acts)])
        out.append(Entry(suite, "teacher", d, spec))
    return out


def _bbob(targets, instances=None):
    """BBOB at the GaaB dimensions.

    Default: one function per target, cycling through the 24, so BBOB has the
    GaaB dimension profile.  With ``instances=K``: every target dimension gets
    all 24 functions x instances 1..K (Malan & Munoz GECCO '25 use 24 x 15 at
    their one dimension), so no function is missing and the BBOB side of a
    GaaB-vs-BBOB separation rests on more than a handful of points.
    """
    if instances is None:
        return [Entry("bbob", "bbob", d, fid=1 + i % 24) for i, (d, _, _) in enumerate(targets)]
    return [
        Entry("bbob", "bbob", d, instance=iid, fid=fid)
        for d, _, _ in targets
        for fid in range(1, 25)
        for iid in range(1, instances + 1)
    ]


def _op_variant(suite, targets, path, op, tolerance):
    """GaaB under another operation, from a screened variant suite (only what groks).

    The partner is the paired GaaB problem itself with only ``op`` changed, when
    that variant grokked; otherwise the nearest-dimension screened variant left.
    """
    from gaab.problem import GrokkingSuite

    variants = GrokkingSuite.load(path)
    pool = sorted(variants.specs, key=lambda s: s.name)
    index = {s.name: k for k, s in enumerate(pool)}
    dims, used, rng = [s.n_variables for s in pool], set(), np.random.default_rng(0)
    out = []
    # Two passes, so a fallback pick can never take another target's exact twin.
    twins = [index.get(replace(spec, op=op).name) for _, spec, _ in targets]
    used.update(k for k in twins if k is not None)
    for (d, _, _), twin in zip(targets, twins):
        k = twin if twin is not None else _pick(suite, d, dims, used, rng, tolerance)
        if k is not None:
            out.append(Entry(suite, "gaab", d, pool[k], variants.instances_for(pool[k])[0]))
    return _warn_unpaired(suite, len(targets), out)


def _parity(suite, targets, path, tolerance):
    """Sparse parity, from a screened parity suite (only what groks)."""
    from gaab.parity_bench import load_suite

    pool = load_suite(path)
    dims, used, rng = [s.n_variables for s, _ in pool], set(), np.random.default_rng(0)
    out = []
    for d, _, _ in targets:
        k = _pick(suite, d, dims, used, rng, tolerance)
        if k is not None:
            out.append(Entry(suite, "parity", d, pool[k][0], pool[k][1][0]))
    return _warn_unpaired(suite, len(targets), out)


def partners(suite, targets, sources):
    family, _, variant = suite.partition("-")
    acts = ("quad",) if variant == "quad" else _ACTS
    if suite == "gaab":
        return _gaab_variant(suite, targets)
    if suite in ("gaab-relu", "gaab-tanh"):
        return _gaab_variant(suite, targets, activation=variant)
    if suite == "gaab-rand":
        return _gaab_variant(suite, targets, op="rand")
    if suite == "gaab-rejects":
        return _rejects(targets, sources["reference"], sources["tolerance"])
    if suite in ("gaab-sub", "gaab-mul"):
        return _op_variant(suite, targets, sources[variant], variant, sources["tolerance"])
    if suite == "parity":
        return _parity(suite, targets, sources["parity"], sources["tolerance"])
    if suite == "bbob":
        return _bbob(targets, sources.get("bbob_instances"))
    builder = {"mnist": _mnist, "cornn": _cornn, "tabular": _tabular, "teacher": _teacher}
    return builder[family](suite, targets, acts)
