#!/usr/bin/env python
"""Direct landscape probes: local minima and plateaus across the differentiable suites.

Rather than infer landscape properties through ELA proxies (as the paper does),
measure them head-on on every NN-training suite (GaaB, MNIST-MLP, CORNN, tabular,
teacher-student) and on the controls, which are all differentiable:

* LOCAL MINIMA -- from K random restarts, run Adam to a stationary point; record
  the final objective and the held-out generalization there.  Report, per problem,
  the number of distinct minima (distinct (loss, generalization) outcomes) and the
  mean / spread of their generalization.  Grokking should show a WIDE spread
  (memorizing vs generalizing basins); a plain classifier should not.

* PLATEAUS / NEUTRALITY -- (a) a random-walk neutrality ratio: fraction of small
  steps that change f by less than 1% of its sample std; (b) basin flatness: at
  each found minimum, the fraction of small random perturbations that keep f within
  that threshold of the minimum.  Higher = flatter / more plateaus.

Fair by construction: the problems come from :func:`gaab.comparison.build_comparison`,
so every suite sits at the GaaB sample's dimensions, and every probe uses the same
restarts, steps, box and step sizes.  Generalization is reported *above chance*,
``(g - chance) / (1 - chance)`` -- 0 = a trivial predictor (accuracy 1/classes,
or R^2 = 0), 1 = perfect -- since chance accuracy ranges from 1/p on GaaB to 1/2 on
a binary tabular task.  The score is floored at -1: test R^2 is unbounded below
(a badly extrapolating regressor can score -80) while below-chance accuracy never
goes under -1/(classes-1), so the floor keeps both on one scale.  Runs locally
(no bench-atlas).

    python scripts/landscape_probes.py --gaab-sample 10 --restarts 50 --steps 800 \
        --out results/landscape
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from landscape_probes_plot import plot_landscape  # noqa: E402


# --------------------------------------------------------------------------- #
# Problem wrappers: a uniform (f, loss_and_grad, generalization, lb, ub, n) interface
# --------------------------------------------------------------------------- #
class _Probe:
    def __init__(self, name, suite, dim, f, lg, gen, lb, ub):
        self.name, self.suite, self.dim = name, suite, dim
        self.f, self.lg, self.gen = f, lg, gen
        self.lb, self.ub = lb, ub


def comparison_probes(suites, gaab_suite, gaab_sample, control_sample, reference_suite):
    """One probe per dimension-matched comparison problem (see gaab.comparison)."""
    from gaab.comparison import build_comparison, entry_objective

    entries = build_comparison(
        gaab_suite,
        gaab_sample,
        suites=suites,
        control_sample=control_sample,
        reference_suite=reference_suite,
    )
    out = []
    for e in entries:
        obj, lg, gen, chance = entry_objective(e)
        out.append(
            _Probe(
                e.spec.name,
                e.suite,
                e.dimension,
                f=lambda t, o=obj: float(o(t)),
                lg=lg,
                gen=lambda t, g=gen, c=chance: max(-1.0, (float(g(t)) - c) / (1.0 - c)),
                lb=e.spec.lb,
                ub=e.spec.ub,
            )
        )
    return out


# --------------------------------------------------------------------------- #
def adam_descent(lg, x0, lb, ub, steps, lr=0.08):
    """Adam to a stationary point; also report the fraction of steps on a plateau.

    A step is "on a plateau" when the objective changes by < 0.1% of the run's
    total descent -- so the plateau fraction is how much of the optimization is
    stuck making no progress (grokking is exactly a long loss plateau).
    """
    x = x0.copy()
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    b1, b2, eps = 0.9, 0.999, 1e-8
    g = np.zeros_like(x)
    fs = np.empty(steps)
    for t in range(1, steps + 1):
        f, g = lg(x)
        fs[t - 1] = f
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        x = x - lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
        np.clip(x, lb, ub, out=x)
    total_drop = fs[0] - fs[-1]
    if total_drop > 1e-9:
        tol = 1e-3 * total_drop
        plateau_frac = float(np.mean(np.abs(np.diff(fs)) < tol))
    else:
        plateau_frac = 1.0
    return x, float(np.linalg.norm(g)), plateau_frac


def find_minima(p: _Probe, restarts, steps, rng):
    rows = []
    for _r in range(restarts):
        x0 = rng.uniform(p.lb, p.ub, p.dim)
        x, gnorm, plateau = adam_descent(p.lg, x0, p.lb, p.ub, steps)
        rows.append(
            {
                "obj": p.f(x),
                "gen": p.gen(x),
                "grad_norm": gnorm,
                "plateau_frac": plateau,
                "x": x,
            }
        )
    return rows


def count_distinct(minima):
    """Distinct (loss, generalization) outcomes among converged restarts."""
    keys = {(round(m["obj"], 2), round(m["gen"] / 0.02) * 0.02) for m in minima}
    return len(keys)


def neutrality(p: _Probe, rng, n_walks=20, steps=120, step_frac=0.05):
    sample = rng.uniform(p.lb, p.ub, (300, p.dim))
    fs = np.array([p.f(x) for x in sample])
    thr = 0.01 * (fs.std() + 1e-12)
    flat = tot = 0
    sigma = step_frac * (p.ub - p.lb)
    for _ in range(n_walks):
        x = rng.uniform(p.lb, p.ub, p.dim)
        fx = p.f(x)
        for _ in range(steps):
            xn = np.clip(x + rng.normal(0, sigma, p.dim), p.lb, p.ub)
            fn = p.f(xn)
            flat += abs(fn - fx) < thr
            tot += 1
            x, fx = xn, fn
    return flat / tot, thr


def basin_flatness(p: _Probe, minima, rng, thr, n_perturb=60, radius=0.05):
    """Fraction of small perturbations around each minimum that stay within thr."""
    sigma = radius * (p.ub - p.lb)
    vals = []
    for m in minima:
        x0, f0 = m["x"], m["obj"]
        within = sum(
            abs(p.f(np.clip(x0 + rng.normal(0, sigma, p.dim), p.lb, p.ub)) - f0) < thr
            for _ in range(n_perturb)
        )
        vals.append(within / n_perturb)
    return float(np.mean(vals)) if vals else float("nan")


def main():
    from gaab.comparison import DIFFERENTIABLE, MAIN_SUITES

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gaab-suite", default="suites/grokking_v1_robust.json")
    ap.add_argument(
        "--reference-suite",
        default="suites/grokking_v1.json",
        help="screened suite whose complement gaab-rejects draws from",
    )
    ap.add_argument("--gaab-sample", type=int, default=10)
    ap.add_argument(
        "--suites",
        nargs="+",
        default=[s for s in MAIN_SUITES if s in DIFFERENTIABLE],
        choices=DIFFERENTIABLE,
    )
    ap.add_argument("--control-sample", type=int, default=None)
    ap.add_argument("--restarts", type=int, default=50)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/landscape")
    args = ap.parse_args()

    probes = comparison_probes(
        args.suites,
        args.gaab_suite,
        args.gaab_sample,
        args.control_sample,
        args.reference_suite,
    )
    dims = pd.DataFrame({"suite": [p.suite for p in probes], "dim": [p.dim for p in probes]})
    print(f"{len(probes)} problems, dimension-matched to GaaB:")
    print(dims.groupby("suite")["dim"].describe()[["count", "min", "50%", "max"]].to_string())

    rng = np.random.default_rng(args.seed)
    rows = []
    for i, p in enumerate(probes):
        minima = find_minima(p, args.restarts, args.steps, rng)
        conv = [m for m in minima if m["grad_norm"] < 0.5]  # reached a stationary point
        use = conv if conv else minima
        neut, _ = neutrality(p, rng)
        gen = np.array([m["gen"] for m in use])
        rows.append(
            {
                "problem": p.name,
                "suite": p.suite,
                "dim": p.dim,
                "n_restarts": len(minima),
                "n_converged": len(conv),
                "n_distinct_minima": count_distinct(use),
                "mean_gen": float(gen.mean()),
                "std_gen": float(gen.std()),
                "min_gen": float(gen.min()),
                "max_gen": float(gen.max()),
                "best_obj": float(min(m["obj"] for m in use)),
                "grad_at_min": float(np.mean([m["grad_norm"] for m in use])),
                "plateau_frac": float(np.mean([m["plateau_frac"] for m in use])),
                "neutrality": neut,
            }
        )
        r = rows[-1]
        print(
            f"[{i + 1}/{len(probes)}] {p.suite:13s} d={p.dim:3d} "
            f"minima={r['n_distinct_minima']:2d} "
            f"gen={r['mean_gen']:.2f}+-{r['std_gen']:.2f} "
            f"[{r['min_gen']:.2f},{r['max_gen']:.2f}] "
            f"plateau={r['plateau_frac']:.2f} neutral={neut:.2f}"
        )

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "landscape_probes.csv", index=False)

    plot_landscape(df, out / "landscape_minima_plateaus.png")

    print("\n=== by suite (mean over problems) ===")
    agg = df.groupby("suite").agg(
        n_distinct_minima=("n_distinct_minima", "mean"),
        mean_gen_of_minima=("mean_gen", "mean"),
        gen_spread_within_problem=("std_gen", "mean"),
        worst_minimum_gen=("min_gen", "mean"),
        best_minimum_gen=("max_gen", "mean"),
        plateau_frac=("plateau_frac", "mean"),
        neutrality=("neutrality", "mean"),
    )
    print(agg.round(3).to_string())
    print(f"\nwrote {out}/landscape_probes.csv")


if __name__ == "__main__":
    main()
