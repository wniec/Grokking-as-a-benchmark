#!/usr/bin/env python
"""Refine a global-min-gated suite with robustness + consistency filters.

The global-min gate (``scripts/globalmin_gate.py``) keeps a ``(spec, instance)``
pair when the deepest minimum found is the generalizing one.  But that decision
is made at ``gap == 0``: the generalizer only has to sit *infinitesimally* below
the best memorizer.  On the K=64 run ~18% of kept instances clear the bar by
less than 5% of ``f`` -- thin enough that a different restart seed could flip
them -- and 57 specs keep some instances while dropping others, so their
character is not stable across seeds.

This pass hardens the gated result without any new descents, reading only the
gate's own ``globalmin.csv``:

* **Robustness band.**  A gate-kept instance survives only if the generalizer is
  deeper than the best memorizer by at least ``--band`` *relative* to ``|f|``
  (``(f_mem - f_gen) / |f_mem| >= band``).  Instances inside the band are
  *quarantined*: not a clean keep, not a genuine memorizer.
* **Consistency.**  A spec survives only if at least ``--min-keep-fraction`` of
  its gated instances are robust-kept (default 1.0 = unanimous).  A spec that
  behaves one way on one seed and another on the next is not a stable benchmark
  problem.

Writes the refined suite JSON and ``<out-dir>/refine_quarantine.csv`` (every
gated instance, its robust verdict, and the reason it was dropped).

    python scripts/refine_suite.py \
        --suite suites/grokking_v1.json \
        --reports results/globalmin/globalmin.csv \
        --out suites/grokking_v1_robust.json \
        --band 0.05 --min-keep-fraction 1.0
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from gaab.problem import GrokkingSuite  # noqa: E402


def refine(reports: pd.DataFrame, band: float, min_keep_fraction: float):
    """Apply the robustness band and consistency rule to gate reports.

    Returns ``(detail, spec_instances, surviving_specs)`` where ``detail`` is the
    per-instance frame (with ``rel_margin``, ``robust_keep`` and ``reason``) and
    ``spec_instances`` maps each surviving spec name to its kept instance ids.
    """
    df = reports.copy()

    # Relative margin: how far below the best memorizer the generalizer sits.
    # When no memorizer was found, the margin is effectively unbounded (safe).
    mem = df["best_mem_objective"].to_numpy(dtype=float)
    gen = df["best_gen_objective"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = (mem - gen) / np.maximum(np.abs(mem), 1e-12)
    rel = np.where(np.isnan(mem), np.inf, rel)  # no memorizer -> keep
    df["rel_margin"] = rel

    gate_kept = df["keep"].to_numpy(dtype=bool)
    in_band = df["rel_margin"].to_numpy() < band
    robust_keep = gate_kept & ~in_band
    df["robust_keep"] = robust_keep

    reason = np.where(
        robust_keep,
        "keep",
        np.where(gate_kept & in_band, "quarantine_thin_margin", df["verdict"]),
    )
    df["reason"] = reason

    # Consistency: a spec survives iff enough of its gated instances are robust.
    frac = df.groupby("problem")["robust_keep"].transform("mean")
    df["spec_keep_fraction"] = frac
    spec_survives = frac >= min_keep_fraction
    # A surviving spec contributes only its robust-kept instances.
    df["final_keep"] = df["robust_keep"] & spec_survives
    df.loc[df["robust_keep"] & ~spec_survives, "reason"] = "drop_inconsistent_spec"

    spec_instances: dict[str, list[int]] = {}
    for name, grp in df[df["final_keep"]].groupby("problem", sort=False):
        spec_instances[name] = sorted(int(i) for i in grp["instance"])

    return df, spec_instances


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", required=True, help="input suite JSON (specs source)")
    parser.add_argument("--reports", required=True, help="globalmin.csv from the gate")
    parser.add_argument("--out", required=True, help="path for the refined suite JSON")
    parser.add_argument("--out-dir", default="results/globalmin")
    parser.add_argument(
        "--band",
        type=float,
        default=0.05,
        help="relative f-margin a kept instance must clear (default 0.05)",
    )
    parser.add_argument(
        "--min-keep-fraction",
        type=float,
        default=1.0,
        help="fraction of a spec's gated instances that must survive (default 1.0 = unanimous)",
    )
    args = parser.parse_args(argv)

    suite = GrokkingSuite.load(args.suite)
    reports = pd.read_csv(args.reports)
    if len(reports) == 0:
        print("Empty reports; nothing to refine.", file=sys.stderr)
        return 1

    detail, spec_instances = refine(reports, args.band, args.min_keep_fraction)

    os.makedirs(args.out_dir, exist_ok=True)
    quarantine_path = os.path.join(args.out_dir, "refine_quarantine.csv")
    cols = [
        "problem",
        "instance",
        "p",
        "rank",
        "reg_strength",
        "verdict",
        "best_gen_objective",
        "best_mem_objective",
        "rel_margin",
        "robust_keep",
        "spec_keep_fraction",
        "final_keep",
        "reason",
    ]
    detail[cols].to_csv(quarantine_path, index=False)

    # --- report ---
    n_gate_kept = int(reports["keep"].sum())
    n_band = int((detail["reason"] == "quarantine_thin_margin").sum())
    n_inconsistent = int((detail["reason"] == "drop_inconsistent_spec").sum())
    kept_specs = [s for s in suite.specs if s.name in spec_instances]
    n_inst = sum(len(v) for v in spec_instances.values())

    print(f"Gate-kept instances:        {n_gate_kept}")
    print(f"  quarantined (band < {args.band}):  -{n_band}")
    print(f"  dropped (inconsistent spec):   -{n_inconsistent}")
    print(f"Robust instances kept:      {n_inst}")
    print(
        f"Specs: {len(kept_specs)} / {len(suite.specs)} survive "
        f"(min_keep_fraction={args.min_keep_fraction})"
    )
    print("\nreason breakdown (per instance):")
    print(detail["reason"].value_counts().to_string())

    if not kept_specs:
        print("\nNo spec survived; nothing written.")
        return 1

    refined = GrokkingSuite(
        [s.with_id(i + 1) for i, s in enumerate(kept_specs)],
        instances=list(suite.instances),
        spec_instances={s.name: spec_instances[s.name] for s in kept_specs},
    )
    refined.save(args.out)
    print(f"\nWrote {len(kept_specs)} specs / {n_inst} instances -> {args.out}")
    print(f"Quarantine detail -> {quarantine_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
