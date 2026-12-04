import importlib.util
import os

import pandas as pd
import pytest

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "scripts",
    "refine_suite.py",
)
_spec = importlib.util.spec_from_file_location("refine_suite", _PATH)
refine_suite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(refine_suite)
refine = refine_suite.refine


def _row(problem, instance, keep, verdict, gen, mem):
    return {
        "problem": problem,
        "instance": instance,
        "p": 7,
        "rank": 4,
        "reg_strength": 1e-3,
        "best_gen_objective": gen,
        "best_mem_objective": mem,
        "verdict": verdict,
        "keep": keep,
    }


def test_band_quarantines_thin_margins():
    # One comfortable keep (10% margin), one thin keep (0.5% margin).
    rows = [
        _row("A", 1, True, "generalizing_global", gen=0.90, mem=1.00),  # 10% margin
        _row("A", 2, True, "generalizing_global", gen=0.995, mem=1.00),  # 0.5% margin
    ]
    detail, spec_instances = refine(pd.DataFrame(rows), band=0.05, min_keep_fraction=0.0)
    reasons = dict(zip(detail["instance"], detail["reason"]))
    assert reasons[1] == "keep"
    assert reasons[2] == "quarantine_thin_margin"
    # With a tolerant consistency rule the spec still survives, on instance 1 only.
    assert spec_instances["A"] == [1]


def test_unanimous_consistency_drops_split_specs():
    rows = [
        _row("A", 1, True, "generalizing_global", gen=0.5, mem=1.0),   # robust keep
        _row("A", 2, False, "memorizing_global", gen=0.9, mem=0.8),    # genuine drop
        _row("B", 1, True, "generalizing_global", gen=0.5, mem=1.0),   # robust keep
        _row("B", 2, True, "generalizing_global", gen=0.4, mem=1.0),   # robust keep
    ]
    detail, spec_instances = refine(pd.DataFrame(rows), band=0.05, min_keep_fraction=1.0)
    # A is split (0.5) -> dropped entirely; B is unanimous -> both instances kept.
    assert "A" not in spec_instances
    assert spec_instances["B"] == [1, 2]
    a1 = detail[(detail["problem"] == "A") & (detail["instance"] == 1)].iloc[0]
    assert a1["reason"] == "drop_inconsistent_spec"


def test_missing_memorizer_counts_as_safe_keep():
    rows = [_row("A", 1, True, "generalizing_global", gen=0.5, mem=float("nan"))]
    detail, spec_instances = refine(pd.DataFrame(rows), band=0.5, min_keep_fraction=1.0)
    assert detail.iloc[0]["reason"] == "keep"
    assert spec_instances["A"] == [1]


def test_fraction_threshold_keeps_only_surviving_instances():
    rows = [
        _row("A", 1, True, "generalizing_global", gen=0.5, mem=1.0),  # robust keep
        _row("A", 2, False, "memorizing_global", gen=0.9, mem=0.8),   # genuine drop
    ]
    # 0.5 keep fraction clears a 0.5 threshold, but only the robust instance is kept.
    _, spec_instances = refine(pd.DataFrame(rows), band=0.05, min_keep_fraction=0.5)
    assert spec_instances["A"] == [1]
