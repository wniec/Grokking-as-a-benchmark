#!/usr/bin/env python
"""Run ALL benchmark-characterization analysis locally, on downloaded HPC data.

One command for the whole study.  Point it at the directory you downloaded from
``hpc/generate_data.slurm`` (containing ela.csv, aocc.csv, timing.csv,
generalization.csv) and it produces every figure and headline number:

  from the downloaded data (no bench-atlas needed -- just reads CSVs):
    * <results>/suite_landscape.png            ELA map, distance from GaaB of every
                                               suite and control, dimension check
    * <results>/bench_atlas_verdict.png        ELA map + optimizer discrimination
    * <results>/generalization_vs_objective.png  obj vs generalization AOCC on GaaB
    * <results>/discrimination.png             which metrics (objective, generalization,
                                               grokking strength) separate the optimizers

  computed locally (differentiable NN landscapes; needs scikit-learn):
    * <results>/landscape/landscape_minima_plateaus.png   local minima + plateaus

    uv run --extra analysis python scripts/analyze.py --results results/atlas

Add --no-probes to skip the (~20 min) local landscape probe, or --quick for a
fast, lower-resolution probe.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(script: str, *args: str) -> bool:
    cmd = [sys.executable, str(HERE / script), *map(str, args)]
    print(f"\n$ {' '.join(cmd[1:])}\n" + "-" * 70)
    return subprocess.run(cmd, cwd=HERE.parent).returncode == 0


def suite_files(gaab_suite):
    """``(gaab_suite, reference_suite)``, chosen as ``hpc/generate_data.slurm`` does."""
    suites = Path(__file__).resolve().parent.parent / "suites"
    if gaab_suite is None:
        v2 = suites / "grokking_v2_stable.json"
        gaab_suite = v2 if v2.exists() else suites / "grokking_v1_robust.json"
    gaab_suite = Path(gaab_suite)
    if gaab_suite.name.endswith("_stable.json"):
        return gaab_suite, gaab_suite.with_name(gaab_suite.name.replace("_stable.json", ".json"))
    return gaab_suite, suites / "grokking_v1.json"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--results",
        default="results/atlas",
        help="directory downloaded from hpc/generate_data.slurm",
    )
    ap.add_argument(
        "--no-probes",
        action="store_true",
        help="skip the local landscape-probe experiment (minima/plateaus)",
    )
    ap.add_argument("--quick", action="store_true", help="fast, lower-resolution landscape probe")
    ap.add_argument(
        "--gaab-sample",
        type=int,
        default=12,
        help="GaaB problems in the landscape probe; every other suite is matched to them",
    )
    ap.add_argument(
        "--gaab-suite",
        default=None,
        help="suite to probe; must be the one the results came from "
        "(default: suites/grokking_v2_stable.json if present, else grokking_v1_robust.json)",
    )
    ap.add_argument("--control-sample", type=int, default=6, help="problems per control suite")
    ap.add_argument(
        "--no-controls",
        action="store_true",
        help="probe the main suites only (no controls, no other grokking tasks)",
    )
    args = ap.parse_args()

    r = Path(args.results)
    if not (r / "ela.csv").exists():
        sys.exit(f"no ela.csv in {r} -- download the output of hpc/generate_data.slurm first")

    outputs = []

    # 1-2) figures straight from the downloaded CSVs
    if run("analyze_suites.py", "--results", r):
        outputs.append(r / "suite_landscape.png")
    if run("plot_bench_atlas.py", "--results", r):
        outputs += [r / "bench_atlas_verdict.png", r / "generalization_vs_objective.png"]

    # which metrics separate the optimizers beyond seed noise, grokking included
    if (r / "generalization.csv").exists() and run("discrimination.py", "--results", r):
        outputs.append(r / "discrimination.png")

    # 3) local, from-scratch landscape probes (multistart minima + plateaus), on
    #    every differentiable suite, dimension-matched to the GaaB sample
    from gaab.comparison import CONTROL_SUITES, DIFFERENTIABLE, GROKKING_TASKS, MAIN_SUITES

    gaab_suite, reference_suite = suite_files(args.gaab_suite)
    print(f"probing {gaab_suite.name} (reference {reference_suite.name})")
    probe_suites = [s for s in MAIN_SUITES if s in DIFFERENTIABLE]
    if not args.no_controls:
        # sub / mul have a suite only if some of their problems grokked
        tasks = [
            t
            for t in GROKKING_TASKS
            if t == "parity"
            or gaab_suite.with_name(f"{gaab_suite.stem}_{t.removeprefix('gaab-')}.json").exists()
        ]
        probe_suites += list(CONTROL_SUITES) + tasks
    if not args.no_probes:
        restarts, steps = (12, 400) if args.quick else (40, 1500)
        if run(
            "landscape_probes.py",
            "--gaab-suite",
            gaab_suite,
            "--reference-suite",
            reference_suite,
            "--gaab-sample",
            args.gaab_sample,
            "--control-sample",
            args.control_sample,
            "--suites",
            *probe_suites,
            "--restarts",
            restarts,
            "--steps",
            steps,
            "--out",
            r / "landscape",
        ):
            outputs.append(r / "landscape" / "landscape_minima_plateaus.png")

    print("\n" + "=" * 70 + "\nwrote:")
    for o in outputs:
        print(f"  {o}" + ("" if o.exists() else "  (MISSING)"))


if __name__ == "__main__":
    main()
