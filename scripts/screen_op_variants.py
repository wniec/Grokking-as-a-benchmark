#!/usr/bin/env python
"""Screen a suite's problems under another operation, keeping those that still grok.

The shipped suite was screened (and gated) for modular *addition*.  To ask whether
GaaB's landscape signature belongs to grokking or only to ``a + b mod p``, the
comparison also needs grokking problems on other operations.  This swaps ``op``
on every spec of a suite (same architecture, regularization and split), runs the
same reference screen the suite was built with, and writes a suite of the
``(spec, instance)`` pairs that grok, plus a screening summary CSV.

    python scripts/screen_op_variants.py --op sub --jobs 14 \\
        --out suites/grokking_v1_robust_sub.json

Note the variants are screened, not passed through the global-minimum gate.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
from dataclasses import replace  # noqa: E402

import pandas as pd  # noqa: E402

from gaab.parallel import map_unordered  # noqa: E402
from gaab.problem import GrokkingSuite  # noqa: E402
from gaab.screening import AdamSettings, _screen_worker, filter_specs  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", default="suites/grokking_v1_robust.json")
    ap.add_argument("--op", required=True, choices=["sub", "mul"])
    ap.add_argument("--steps", type=int, default=AdamSettings().steps)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", required=True, help="path for the screened variant suite JSON")
    ap.add_argument("--summary-dir", default="results", help="where the screening CSV goes")
    args = ap.parse_args(argv)

    suite = GrokkingSuite.load(args.suite)
    variants = [replace(s, op=args.op) for s in suite.specs]
    # Each variant is screened on the instances its original was curated with,
    # so it differs from the original in the operation alone.
    settings = AdamSettings(steps=args.steps)
    payloads = [
        (spec.to_dict(), inst, settings, (0.99, 0.95, 2.0))
        for spec, original in zip(variants, suite.specs)
        for inst in suite.instances_for(original)
    ]
    reports = pd.DataFrame(list(map_unordered(_screen_worker, payloads, args.jobs)))

    kept, spec_instances, summary = filter_specs(variants, reports)
    os.makedirs(args.summary_dir, exist_ok=True)
    summary.to_csv(os.path.join(args.summary_dir, f"screen_{args.op}_summary.csv"), index=False)
    print(reports["verdict"].value_counts().to_string())
    if not kept:
        print("nothing grokked; no suite written")
        return 1
    GrokkingSuite(kept, instances=list(suite.instances), spec_instances=spec_instances).save(
        args.out
    )
    n_inst = sum(len(v) for v in spec_instances.values())
    print(f"kept {len(kept)}/{len(variants)} specs ({n_inst} instances) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
