"""How reliably does a problem grok?  The reference screen from many starts.

Screening (:mod:`gaab.screening`) runs the reference optimizer from *one*
initialization per ``(spec, instance)``, so "this problem groks" may only mean
"it groks from that start".  This module repeats the same run from several fresh
initializations -- never the one screening selected on, which would bias the rate
upwards -- and keeps the instances that grok from enough of them.

Every finished run is appended to a CSV at once.  Calling :func:`run_starts` again
with the same file runs only what is missing, so an interrupted job resumes, more
starts can be added later, and re-filtering at another rate is free.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from gaab.parallel import map_unordered
from gaab.problem import GrokkingSuite, ProblemSpec
from gaab.screening import AdamSettings, screen_problem

#: Start ``k`` uses init seed ``START_SEED + k``; screening uses the (small)
#: instance id as its seed, so the two never coincide.
START_SEED = 1_000_000

#: Columns that must agree between a saved CSV and the run being added to it.
_SETTINGS = ("steps", "lr", "eval_every", "train_threshold", "test_threshold", "early_factor")


def _start_worker(payload):
    """Process-pool entry point; one reference run from one start."""
    spec_dict, instance, start, settings, thresholds = payload
    spec = ProblemSpec.from_dict(spec_dict)
    report = screen_problem(spec, instance, settings, *thresholds, init_seed=START_SEED + start)
    used = (settings.steps, settings.lr, settings.eval_every, *thresholds)
    return {**report.as_row(), "start": start, **dict(zip(_SETTINGS, used))}


def run_starts(
    suite: GrokkingSuite,
    path: str,
    starts: int = 10,
    settings: AdamSettings = AdamSettings(),
    thresholds: Sequence[float] = (0.99, 0.95, 2.0),
    jobs: int = 1,
    verbose: bool = True,
):
    """Run every ``(spec, instance)`` from ``starts`` inits; return all their reports.

    ``thresholds`` is ``(train, test, early_factor)``, as in ``screen_problem``.
    """
    import pandas as pd

    wanted = {
        (spec.name, int(instance), start): (
            spec.to_dict(),
            int(instance),
            start,
            settings,
            tuple(thresholds),
        )
        for start in range(starts)  # start-major: an interrupted run stays balanced
        for spec in suite.specs
        for instance in suite.instances_for(spec)
    }
    keys = ["problem", "instance", "start"]
    done = set()
    if os.path.exists(path):
        saved = pd.read_csv(path)
        used = (settings.steps, settings.lr, settings.eval_every, *thresholds)
        for name, value in zip(_SETTINGS, used):
            if (saved[name] != value).any():
                raise ValueError(
                    f"{path} was made with a different {name} ({saved[name].iloc[0]:g}, "
                    f"now {value:g}); use another output directory."
                )
        done = set(saved[keys].itertuples(index=False, name=None))

    todo = [payload for key, payload in wanted.items() if key not in done]
    if verbose:
        print(f"{len(wanted)} runs, {len(wanted) - len(todo)} already in {path}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for n, row in enumerate(map_unordered(_start_worker, todo, jobs), start=1):
        pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        if verbose:
            print(
                f"[{n:>5}/{len(todo)}] {row['problem']} i{row['instance']} "
                f"start {row['start']} -> {row['verdict']}",
                flush=True,
            )

    reports = pd.read_csv(path)
    mask = [key in wanted for key in reports[keys].itertuples(index=False, name=None)]
    return reports[mask].reset_index(drop=True)


def rate_table(reports, min_rate: float = 0.6):
    """One row per ``(problem, instance)``: how often each outcome happened, and ``kept``."""
    reports = reports.assign(
        grokking=reports["verdict"] == "grokking",
        early=reports["verdict"] == "early_generalization",
        unfit=reports["verdict"].isin(["no_memorization", "divergence"]),
        memorized=reports["verdict"] == "no_generalization",
    )
    table = (
        reports.groupby(["problem", "instance"], sort=False)
        .agg(
            n_variables=("n_variables", "first"),
            p=("p", "first"),
            rank=("rank", "first"),
            reg_strength=("reg_strength", "first"),
            train_frac=("train_frac", "first"),
            starts=("start", "nunique"),
            grokking_rate=("grokking", "mean"),
            early_rate=("early", "mean"),
            memorized_rate=("memorized", "mean"),
            unfit_rate=("unfit", "mean"),
        )
        .reset_index()
    )
    table["kept"] = table["grokking_rate"] >= min_rate - 1e-12
    return table


def filter_suite(suite: GrokkingSuite, table) -> GrokkingSuite | None:
    """The suite reduced to the kept instances; ``None`` if nothing is kept."""
    kept: dict[str, list[int]] = {}
    for row in table[table["kept"]].itertuples():
        kept.setdefault(row.problem, []).append(int(row.instance))
    specs = [s for s in suite.specs if s.name in kept]
    if not specs:
        return None
    return GrokkingSuite(
        [s.with_id(i + 1) for i, s in enumerate(specs)],
        instances=suite.instances,
        spec_instances={name: sorted(ids) for name, ids in kept.items()},
    )
