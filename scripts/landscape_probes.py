#!/usr/bin/env python
"""Direct landscape probes: local minima and plateaus, GaaB vs MNIST-MLP.

Rather than infer landscape properties through ELA proxies (as the paper does),
measure them head-on on the two NN-training suites, which are differentiable:

* LOCAL MINIMA -- from K random restarts, run Adam to a stationary point; record
  the final objective and the held-out test accuracy there.  Report, per problem,
  the number of distinct minima (distinct (loss, test-accuracy) outcomes) and the
  mean / spread of their generalization.  Grokking should show a WIDE spread
  (memorizing vs generalizing basins); a plain classifier should not.

* PLATEAUS / NEUTRALITY -- (a) a random-walk neutrality ratio: fraction of small
  steps that change f by less than 1% of its sample std; (b) basin flatness: at
  each found minimum, the fraction of small random perturbations that keep f within
  that threshold of the minimum.  Higher = flatter / more plateaus.

GaaB and MNIST use the same objective f=CE+reg*mean(theta^2) and the same probes,
so differences are the task, not the setup.  Runs locally (no bench-atlas).

    python scripts/landscape_probes.py --gaab-sample 10 --mnist-sample 10 \
        --restarts 50 --steps 800 --out results/landscape
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")


from landscape_probes_plot import plot_landscape  # noqa: E402


# --------------------------------------------------------------------------- #
# Problem wrappers: a uniform (f, loss_and_grad, test_acc, lb, ub, n) interface
# --------------------------------------------------------------------------- #
class _Probe:
    def __init__(self, name, suite, dim, f, lg, test_acc, lb, ub):
        self.name, self.suite, self.dim = name, suite, dim
        self.f, self.lg, self.test_acc = f, lg, test_acc
        self.lb, self.ub = lb, ub


def gaab_probes(sample):
    from gaab import benchatlas
    from gaab.problem import GrokkingSuite

    suite = GrokkingSuite.load("suites/grokking_v1_robust.json")
    specs = sorted(suite.specs, key=lambda s: (s.p, s.reg_strength))
    idx = np.linspace(0, len(specs) - 1, sample).round().astype(int)
    out = []
    for i in dict.fromkeys(idx):
        spec = specs[i]
        inst = suite.instances_for(spec)[0]
        obj = benchatlas._build_objective(spec, inst)  # plain GrokkingObjective
        out.append(
            _Probe(
                spec.name,
                "gaab",
                spec.n_variables,
                f=lambda t, o=obj: float(o(t)),
                lg=lambda t, o=obj: o.loss_and_grad(t),
                test_acc=lambda t, o=obj: float(o.metrics(t).test_accuracy),
                lb=spec.lb,
                ub=spec.ub,
            )
        )
    return out


def mnist_probes(sample):
    from gaab.mnist_bench import _MnistObjective, default_specs

    specs = sorted(
        default_specs(), key=lambda s: (s.n_classes, s.hidden_dim, s.activation, s.reg_strength)
    )
    idx = np.linspace(0, len(specs) - 1, sample).round().astype(int)
    out = []
    for i in dict.fromkeys(idx):
        spec = specs[i]
        obj = _MnistObjective(spec, 1)
        out.append(
            _Probe(
                spec.name,
                "mnist",
                spec.n_variables,
                f=lambda t, o=obj: float(o(t)),
                lg=lambda t, o=obj: o.loss_and_grad(t),
                test_acc=lambda t, o=obj: float(o.test_accuracy(t)),
                lb=spec.lb,
                ub=spec.ub,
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
                "test_acc": p.test_acc(x),
                "grad_norm": gnorm,
                "plateau_frac": plateau,
                "x": x,
            }
        )
    return rows


def count_distinct(minima):
    """Distinct (loss, test-accuracy) outcomes among converged restarts."""
    keys = {(round(m["obj"], 2), round(m["test_acc"] / 0.02) * 0.02) for m in minima}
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaab-sample", type=int, default=10)
    ap.add_argument("--mnist-sample", type=int, default=10)
    ap.add_argument("--restarts", type=int, default=50)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/landscape")
    args = ap.parse_args()

    probes = gaab_probes(args.gaab_sample) + mnist_probes(args.mnist_sample)
    print(
        f"{len(probes)} problems "
        f"(gaab d={[p.dim for p in probes if p.suite == 'gaab']}, "
        f"mnist d={[p.dim for p in probes if p.suite == 'mnist']})"
    )

    rng = np.random.default_rng(args.seed)
    rows = []
    for i, p in enumerate(probes):
        minima = find_minima(p, args.restarts, args.steps, rng)
        conv = [m for m in minima if m["grad_norm"] < 0.5]  # reached a stationary point
        use = conv if conv else minima
        neut, _ = neutrality(p, rng)
        tacc = np.array([m["test_acc"] for m in use])
        rows.append(
            {
                "problem": p.name,
                "suite": p.suite,
                "dim": p.dim,
                "n_restarts": len(minima),
                "n_converged": len(conv),
                "n_distinct_minima": count_distinct(use),
                "mean_test_acc": float(tacc.mean()),
                "std_test_acc": float(tacc.std()),
                "min_test_acc": float(tacc.min()),
                "max_test_acc": float(tacc.max()),
                "best_obj": float(min(m["obj"] for m in use)),
                "grad_at_min": float(np.mean([m["grad_norm"] for m in use])),
                "plateau_frac": float(np.mean([m["plateau_frac"] for m in use])),
                "neutrality": neut,
            }
        )
        r = rows[-1]
        print(
            f"[{i + 1}/{len(probes)}] {p.suite:5s} d={p.dim:3d} "
            f"minima={r['n_distinct_minima']:2d} "
            f"gen={r['mean_test_acc']:.2f}+-{r['std_test_acc']:.2f} "
            f"[{r['min_test_acc']:.2f},{r['max_test_acc']:.2f}] "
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
        mean_gen_of_minima=("mean_test_acc", "mean"),
        gen_spread_within_problem=("std_test_acc", "mean"),
        worst_minimum_gen=("min_test_acc", "mean"),
        best_minimum_gen=("max_test_acc", "mean"),
        plateau_frac=("plateau_frac", "mean"),
        neutrality=("neutrality", "mean"),
    )
    print(agg.round(3).to_string())
    print(f"\nwrote {out}/landscape_probes.csv")


if __name__ == "__main__":
    main()
