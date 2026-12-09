#!/usr/bin/env python
"""Screen a grid of sparse-parity problems; keep the ones that grok.

Builds the parity suite the comparison draws from (``suites/parity_v1.json``),
with the same reference screen and the same keep rule as GaaB: a problem is kept
when at least a third of its instances grok, and only those instances are kept.
The grid spans the GaaB dimension range (``--min-dim`` .. ``--max-dim``) so every
GaaB problem can be paired with a parity problem of its dimension.

    python scripts/screen_parity.py --jobs 15 --out suites/parity_v1.json
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import pandas as pd  # noqa: E402

from gaab.parity_bench import ParitySpec, save_suite, screen  # noqa: E402
from gaab.screening import AdamSettings  # noqa: E402


def grid(args) -> list[ParitySpec]:
    specs = []
    for n, act, reg, m in itertools.product(args.n_bits, args.activations, args.regs, args.points):
        for h in range(1, 64):
            spec = ParitySpec(
                n_bits=n,
                k=args.k,
                hidden_dim=h,
                activation=act,
                reg_strength=reg,
                n_points=m,
                train_frac=args.train_frac,
            )
            if args.min_dim <= spec.n_variables <= args.max_dim and h % args.hidden_step == 0:
                specs.append(spec)
    return specs


def _run(payload):
    spec, instance, steps = payload
    return screen(spec, instance, AdamSettings(steps=steps))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-bits", type=int, nargs="+", default=[10, 12, 14])
    ap.add_argument("--k", type=int, default=3)
    # quad never generalized on parity in the exploratory sweep; tanh grokked most
    # reliably, with small training sets (40-80 points).
    ap.add_argument("--activations", nargs="+", default=["tanh", "relu"])
    ap.add_argument("--regs", type=float, nargs="+", default=[1e-3, 1e-1])
    ap.add_argument("--points", type=int, nargs="+", default=[80, 160])
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--hidden-step", type=int, default=1, help="screen every n-th hidden width")
    ap.add_argument("--min-dim", type=int, default=100)
    ap.add_argument("--max-dim", type=int, default=200)
    ap.add_argument("--instances", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=AdamSettings().steps)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default="results/screen_parity.csv")
    args = ap.parse_args(argv)

    specs = grid(args)
    payloads = [(s, i, args.steps) for s in specs for i in args.instances]
    print(f"screening {len(specs)} parity specs x {len(args.instances)} instances", flush=True)
    with ProcessPoolExecutor(args.jobs) as ex:
        reports = pd.DataFrame(list(ex.map(_run, payloads, chunksize=4)))
    os.makedirs(os.path.dirname(args.summary) or ".", exist_ok=True)
    reports.to_csv(args.summary, index=False)
    print(reports["verdict"].value_counts().to_string())

    groks = reports[reports.verdict == "grokking"].groupby("name")["instance"].apply(sorted)
    kept = [
        (s, groks[s.name])
        for s in specs
        if s.name in groks and len(groks[s.name]) >= len(args.instances) / 3
    ]
    if not kept:
        print("nothing grokked; no suite written")
        return 1
    save_suite(args.out, kept)
    dims = sorted(s.n_variables for s, _ in kept)
    print(f"kept {len(kept)}/{len(specs)} specs (d {dims[0]}..{dims[-1]}) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
