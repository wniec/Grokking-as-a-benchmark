"""The dimension-matched cross-suite comparison: which problems, at which dimensions.

``build_comparison`` samples GaaB problems from a curated suite and, for every
other requested suite, builds one *partner* per (stratified) GaaB problem at the
same dimension -- see :mod:`gaab.dim_matching`.  The result is a flat list of
:class:`Entry` objects, independent of ``bench_atlas``; :func:`entry_problem`
turns one into a ``bench_atlas`` problem and :func:`entry_objective` into a plain
differentiable objective (for the landscape probes).

Suites
------
main:      ``gaab`` (the grokking suite), ``mnist``, ``cornn``, ``tabular``,
           ``teacher`` (the other NN-training suites) and ``bbob``.
controls:  each changes one thing about a main suite --
           ``gaab-relu`` / ``gaab-tanh``  the GaaB problem with GaaB's ``quad``
                                          activation swapped out;
           ``gaab-rand``     the GaaB problem on random labels (no rule to learn);
           ``gaab-rejects``  candidates the grokking screen rejected;
           ``<nn>-quad``     an NN suite with GaaB's ``quad`` activation.
grokking tasks:  other tasks that grok, each screened like GaaB --
           ``gaab-sub`` / ``gaab-mul``  GaaB problems on ``a - b`` / ``a * b mod p``;
           ``parity``        sparse parity, a grokking task with no group structure.
"""

from __future__ import annotations

from dataclasses import replace

from gaab.comparison.entry import Entry
from gaab.comparison.partners import partners
from gaab.dim_matching import DEFAULT_TOLERANCE, stratified_indices

MAIN_SUITES = ("gaab", "mnist", "cornn", "tabular", "teacher", "bbob")
CONTROL_SUITES = (
    "gaab-relu",
    "gaab-tanh",
    "gaab-rand",
    "gaab-rejects",
    "mnist-quad",
    "cornn-quad",
    "tabular-quad",
    "teacher-quad",
)
#: Other grokking tasks: is GaaB's signature grokking's, or modular addition's?
GROKKING_TASKS = ("gaab-sub", "gaab-mul", "parity")
ALL_SUITES = MAIN_SUITES + CONTROL_SUITES + GROKKING_TASKS
#: Suites with analytic gradients (everything but BBOB): the landscape probes need them.
DIFFERENTIABLE = tuple(s for s in ALL_SUITES if s != "bbob")


def build_comparison(
    gaab_suite: str,
    gaab_sample: int,
    suites=MAIN_SUITES,
    sample: int | None = None,
    control_sample: int | None = None,
    reference_suite: str = "suites/grokking_v1.json",
    parity_suite: str = "suites/parity_v1.json",
    tolerance: float = DEFAULT_TOLERANCE,
    box: float | None = None,
    bbob_instances: int | None = None,
) -> list[Entry]:
    """The comparison's problems, every suite matched to the GaaB dimensions.

    ``gaab_sample`` GaaB specs are drawn stratified by ``(p, reg)`` (first curated
    instance each).  A main suite gets ``sample`` partners, a control or grokking
    task ``control_sample`` (default: all ``gaab_sample``), each a dimension-
    stratified subset of the GaaB problems, so every suite has the same dimension
    profile.  ``reference_suite`` is the screened suite whose complement
    ``gaab-rejects`` draws from; ``gaab-sub``/``gaab-mul`` read the screened
    variants next to ``gaab_suite`` (``<stem>_sub.json``) and ``parity`` reads
    ``parity_suite``.  Raises if any pair misses its dimension by more than
    ``tolerance``; a suite drawn from a finite screened pool instead leaves a GaaB
    problem unpaired (with a warning) when nothing in the pool is that close.

    ``box``: if given, every NN-training problem (GaaB and its controls
    included) gets the *nominal* box ``[-box, box]^d`` instead of its spec's own
    (``+-10``).  The NN problems are unconstrained -- nothing clips to this box --
    so it only matters where a tool needs one: IOH metadata and bench-atlas,
    which maps it to ``[0, 1]^d``.  BBOB keeps its ``[-5, 5]``.
    ``bbob_instances``: if given, BBOB gets all 24 functions x that many
    instances at every target dimension (see ``partners._bbob``).
    """
    if box is not None and box <= 0:
        raise ValueError("box must be a positive half-width")
    from gaab.problem import GrokkingSuite

    unknown = set(suites) - set(ALL_SUITES)
    if unknown:
        raise ValueError(f"Unknown suites {sorted(unknown)}; choose from {ALL_SUITES}.")
    gsuite = GrokkingSuite.load(gaab_suite)
    specs = sorted(gsuite.specs, key=lambda s: (s.p, s.reg_strength))
    specs = [specs[i] for i in stratified_indices(len(specs), gaab_sample)]
    pairs = sorted(
        ((s.n_variables, s, gsuite.instances_for(s)[0]) for s in specs), key=lambda t: t[0]
    )

    stem = gaab_suite[: -len(".json")] if gaab_suite.endswith(".json") else gaab_suite
    sources = {
        "reference": reference_suite,
        "sub": f"{stem}_sub.json",  # written by scripts/screen_op_variants.py
        "mul": f"{stem}_mul.json",
        "parity": parity_suite,  # written by scripts/screen_parity.py
        "tolerance": tolerance,
        "bbob_instances": bbob_instances,
    }
    entries: list[Entry] = []
    for suite in suites:
        k = len(pairs) if suite == "gaab" else (sample if suite in MAIN_SUITES else control_sample)
        targets = [pairs[i] for i in stratified_indices(len(pairs), k or len(pairs))]
        entries += partners(suite, targets, sources)

    if box is not None:
        entries = [
            e if e.spec is None else replace(e, spec=replace(e.spec, lb=-box, ub=box))
            for e in entries
        ]
    bad = [e for e in entries if e.rel_dev > tolerance]
    if bad:
        worst = ", ".join(f"{e.suite}:{e.dimension}vs{e.target_dim}" for e in bad[:5])
        raise ValueError(f"{len(bad)} partners miss their dimension by > {tolerance:.0%}: {worst}")
    return entries


def entry_problem(entry: Entry):
    """The ``bench_atlas`` problem for a non-BBOB entry (BBOB is built by the caller)."""
    if entry.family == "bbob":
        raise ValueError("BBOB problems come from bench_atlas.benchmarks.bbob")
    import importlib

    module = "gaab.benchatlas" if entry.family == "gaab" else f"gaab.{entry.family}_bench"
    return importlib.import_module(module).to_problem(entry.spec, entry.instance, entry.suite)


def entry_objective(entry: Entry):
    """``(f, loss_and_grad, generalization, chance)`` for a differentiable entry.

    ``generalization`` is test accuracy (classification) or test R^2 (regression);
    ``chance`` is what a trivial predictor scores (1/classes, or 0 for R^2).
    """
    if entry.family == "gaab":
        from gaab.benchatlas import _build_objective

        obj = _build_objective(entry.spec, entry.instance)
        return obj, obj.loss_and_grad, lambda t: obj.metrics(t).test_accuracy, 1.0 / entry.spec.p
    if entry.family == "bbob":
        raise ValueError("BBOB has no analytic gradient here")
    mlp = entry.spec.build(entry.instance)
    return mlp, mlp.loss_and_grad, mlp.generalization, mlp.chance
