#!/usr/bin/env python
"""Does the weight box ``[spec.lb, spec.ub]`` cut off the grokking solution?

Screening and the global-min gate run the reference Adam *unbounded*, so no
problem was ever rejected because of the box.  The opposite risk is the one
that matters: the benchmark's solvers are clipped into the box, so a curated
problem whose grokking solution (or the route to it) leaves the box may be
unsolvable in the form the benchmark actually poses it.  Grokking is known to
pass through a high-norm memorizing phase before weight decay shrinks it, so
the *trajectory* maximum matters as much as the endpoint.

Per curated (spec, instance):

1. the unbounded reference run (exactly the screening run), recording
   ``max|theta|`` at init, at ``t_fit``, at ``t_gen``, at the end and over the
   whole trajectory, plus which parameter block holds the final maximum;
2. for every ``--boxes`` half-width ``B`` the trajectory exceeds, the same run
   clipped into ``[-B, B]`` after every step (what an in-box solver faces) and
   its screening verdict.  A run that never leaves ``[-B, B]`` is unchanged by
   clipping (Adam is deterministic), so it is not rerun.

Outputs ``<out>/box_audit.csv`` (one row per instance) and a printed summary.

    uv run python scripts/box_audit.py --suite suites/grokking_v1_robust.json \
        --boxes 2 3 5 --jobs 8 --out results/box_audit
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from gaab.parallel import map_unordered
from gaab.problem import GrokkingProblem, GrokkingSuite, ProblemSpec
from gaab.screening import AdamSettings, adam_trajectory, classify


def _at(trace, step, key="max_abs"):
    if step is None:
        return float("nan")
    return next(float(r[key]) for r in trace if int(r["step"]) >= step)


def audit_one(payload) -> dict:
    spec_dict, instance, boxes, steps = payload
    spec = ProblemSpec.from_dict(spec_dict)
    settings = AdamSettings(steps=steps)
    problem = GrokkingProblem(spec, instance=instance, track_history=False)
    theta0 = problem.initial_theta(scale=settings.init_scale)
    theta, trace = adam_trajectory(problem.objective, theta0, settings)
    verdict, t_fit, t_gen, ratio = classify(trace, settings)
    blocks = problem.objective.model.unpack(theta)
    worst_block = max(blocks, key=lambda k: float(np.abs(blocks[k]).max()))
    traj_max = max(float(r["max_abs"]) for r in trace) if trace else float("nan")
    row = {
        "problem": spec.name,
        "instance": instance,
        "n_variables": spec.n_variables,
        "p": spec.p,
        "reg_strength": spec.reg_strength,
        "box": spec.ub,
        "verdict": verdict,
        "t_fit": t_fit,
        "t_gen": t_gen,
        "delay_ratio": ratio,
        "init_max_abs": float(np.abs(theta0).max()),
        "fit_max_abs": _at(trace, t_fit),
        "gen_max_abs": _at(trace, t_gen),
        "final_max_abs": float(np.abs(theta).max()),
        "final_q99_abs": float(np.quantile(np.abs(theta), 0.99)),
        "traj_max_abs": traj_max,
        "final_max_block": worst_block,
        "final_frac_outside_box": float(np.mean(np.abs(theta) > spec.ub)),
    }
    for b in boxes:
        tag = f"clip{b:g}"
        if traj_max <= b:  # never touches the box: clipping changes nothing
            row[f"{tag}_verdict"], row[f"{tag}_t_gen"], row[f"{tag}_rerun"] = verdict, t_gen, False
            continue
        _, ctrace = adam_trajectory(problem.objective, theta0, replace(settings, box=b))
        cverdict, _, ct_gen, _ = classify(ctrace, settings)
        row[f"{tag}_verdict"], row[f"{tag}_t_gen"], row[f"{tag}_rerun"] = cverdict, ct_gen, True
        row[f"{tag}_final_test_accuracy"] = float(ctrace[-1]["test_accuracy"]) if ctrace else np.nan
    return row


def summarize(df: pd.DataFrame, boxes) -> str:
    box = df["box"].iloc[0]
    lines = [f"{len(df)} instances, {df['problem'].nunique()} problems, suite box = ±{box:g}"]
    q = df[["init_max_abs", "fit_max_abs", "gen_max_abs", "final_max_abs", "traj_max_abs"]]
    lines.append("max|theta| quantiles (unbounded reference run):")
    lines.append(q.quantile([0.0, 0.5, 0.9, 0.99, 1.0]).round(2).to_string())
    for b in boxes:
        tag = f"clip{b:g}"
        left = (df["traj_max_abs"] > b).mean()
        end_out = (df["final_max_abs"] > b).mean()
        keep = (df[f"{tag}_verdict"] == "grokking").mean()
        lines.append(
            f"box ±{b:g}: trajectory leaves it {left:.1%}, endpoint outside {end_out:.1%}, "
            f"still groks when clipped {keep:.1%}"
        )
        lost = df[(df["verdict"] == "grokking") & (df[f"{tag}_verdict"] != "grokking")]
        if len(lost):
            lines.append(f"  lost when clipped: {lost[f'{tag}_verdict'].value_counts().to_dict()}")
    lines.append(
        "block holding the final max: " + str(df["final_max_block"].value_counts().to_dict())
    )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--suite", default="suites/grokking_v1_robust.json")
    ap.add_argument("--boxes", type=float, nargs="+", default=[2.0, 3.0, 5.0])
    ap.add_argument("--steps", type=int, default=AdamSettings().steps)
    ap.add_argument("--limit", type=int, default=None, help="first N instances only (pilot)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default="results/box_audit")
    args = ap.parse_args()

    suite = GrokkingSuite.load(args.suite)
    payloads = [
        (s.to_dict(), i, tuple(args.boxes), args.steps)
        for s in suite.specs
        for i in suite.instances_for(s)
    ][: args.limit]
    rows = []
    for k, row in enumerate(map_unordered(audit_one, payloads, args.jobs), start=1):
        rows.append(row)
        print(
            f"[{k:>4}/{len(payloads)}] {row['problem']} i{row['instance']} "
            f"traj max {row['traj_max_abs']:.2f} end {row['final_max_abs']:.2f} "
            + " ".join(f"±{b:g}:{row[f'clip{b:g}_verdict']}" for b in args.boxes),
            flush=True,
        )
    df = pd.DataFrame(rows).sort_values(["problem", "instance"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "box_audit.csv", index=False)
    text = summarize(df, args.boxes)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
