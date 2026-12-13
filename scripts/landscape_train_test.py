#!/usr/bin/env python
"""Train vs test landscapes, gradient features and init-scale sensitivity, on a shared design.

Implements four of the fairness checks Malan & Munoz (GECCO '25) motivate, over
the dimension-matched comparison of :mod:`gaab.comparison`:

* **train vs test landscape** -- every differentiable problem is measured twice,
  on its training objective and on the same objective over the held-out split,
  at the same points.  Per problem: rank correlation of the two landscapes'
  values, mean cosine of their gradients, and the train->test distance in
  (standardized) feature space.  GaaB's thesis predicts a *weaker* coupling
  than for an ordinary classifier.
* **BBOB with enough instances** -- ``--bbob-instances K`` puts all 24
  functions x K instances at every GaaB dimension; separability is reported
  with class sizes, class-balanced, and on equal-size subsamples.
* **region of interest** -- the NN problems are unconstrained; each is sampled
  from its own initialization distribution, scaled by ``alpha``
  (``--roi-scales 0.5 1 2``; Omnigrok's init-scale knob), and BBOB uniformly on
  its standard ``[-5, 5]^d``.  Distances and separability are reported per alpha.
* **gradient features** -- :mod:`gaab.gradfeat` (exact gradients; BBOB by
  finite differences) next to the ELA features.

Every problem of a dimension is built from the same scrambled-Sobol points,
mapped into its region of interest; features use unit-variance design
coordinates and z-scored ``f`` (see :mod:`gaab.comparison.landscapes`), so
neither sampling, region size nor ``f`` scale can pose as a suite difference.
Outputs, in ``--out``:

    features.csv   one row per (problem, alpha, landscape, replicate); BBOB is
                   measured once and joins every alpha in the analysis
    summary.txt    the tables below, printed

Pilot (laptop, minutes):
    uv run python scripts/landscape_train_test.py --gaab-sample 6 \\
        --suites gaab mnist tabular cornn teacher gaab-rand bbob --bbob-instances 1 \\
        --points-per-dim 20 --roi-scales 1 2 --jobs 7 --out results/train_test_pilot
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gaab.comparison import ALL_SUITES, MAIN_SUITES, build_comparison
from gaab.comparison.landscapes import ID_COLUMNS, measure
from gaab.ela import DEFAULT_SETS
from gaab.parallel import map_unordered

KEY = ["suite", "name", "instance", "dimension", "alpha"]


# --------------------------------------------------------------------------- #
# Feature matrix helpers
# --------------------------------------------------------------------------- #
def feature_columns(df: pd.DataFrame, prefix: tuple[str, ...] | None = None) -> list[str]:
    skip = set(ID_COLUMNS) | {"f_finite_frac", "alpha"}
    cols = [
        c
        for c in df.columns
        if c not in skip
        and not c.startswith("tt.")
        and not c.endswith(("error", "error_msg"))
        and pd.api.types.is_numeric_dtype(df[c])
    ]
    if prefix:
        cols = [c for c in cols if c.startswith(prefix)]
    return [c for c in cols if df[c].notna().all() and df[c].std() > 1e-12]


def per_problem(df: pd.DataFrame, landscape: str) -> pd.DataFrame:
    """One row per problem (median over replicates) for one landscape."""
    sub = df[df["landscape"] == landscape]
    num = [c for c in sub.columns if c not in KEY and pd.api.types.is_numeric_dtype(sub[c])]
    return sub.groupby(KEY)[num].median().reset_index()


def zscore(X: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    ref = X if ref is None else ref
    sd = ref.std(0)
    return (X - ref.mean(0)) / np.where(sd > 1e-12, sd, 1.0)


# --------------------------------------------------------------------------- #
# 1. Train vs test
# --------------------------------------------------------------------------- #
def train_test_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per suite x alpha: how coupled the train and test landscapes are."""
    out = []
    for alpha, d in df.groupby("alpha"):
        tr, te = per_problem(d, "train"), per_problem(d, "test")
        both = tr.merge(te, on=KEY, suffixes=("_tr", "_te"))
        feats = feature_columns(d[d["landscape"].isin(["train", "test"])])
        A = both[[f + "_tr" for f in feats]].to_numpy(float)
        B = both[[f + "_te" for f in feats]].to_numpy(float)
        ref = np.vstack([A, B])
        both["feat_dist"] = np.linalg.norm(zscore(A, ref) - zscore(B, ref), axis=1)
        al = per_problem(d, "alignment")
        both = both.merge(al[KEY + [c for c in al.columns if c.startswith("tt.")]], on=KEY)
        g = both.groupby("suite")
        t = g.agg(
            n=("feat_dist", "size"),
            spearman_f=("tt.spearman_f", "median"),
            grad_cos=("tt.grad_cos_mean", "median"),
            grad_cos_neg=("tt.grad_cos_neg_frac", "median"),
            feat_dist=("feat_dist", "median"),
        )
        t.insert(0, "alpha", alpha)
        out.append(t.reset_index())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# --------------------------------------------------------------------------- #
# 2. Separability (GaaB vs each suite, balanced)
# --------------------------------------------------------------------------- #
def _cv_scores(X, y, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    k = int(min(5, np.bincount(y).min()))
    if k < 2:
        return np.nan, np.nan
    clf = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", C=0.1, max_iter=5000)
    )
    cv = StratifiedKFold(k, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p), balanced_accuracy_score(y, p > 0.5)


def separability(df: pd.DataFrame, groups: dict[str, tuple[str, ...] | None], reps: int = 20):
    """GaaB vs every other suite on the train landscape, per alpha and feature group.

    Reports class sizes, a class-balanced CV ROC-AUC / balanced accuracy on all
    problems, and the mean AUC over ``reps`` equal-size subsamples (the larger
    class cut down to the smaller), so an imbalanced panel cannot inflate it.
    """
    rows = []
    for alpha, d in df.groupby("alpha"):
        tr = per_problem(d, "train")
        for gname, prefix in groups.items():
            for other in sorted(set(tr["suite"]) - {"gaab"}):
                sub = tr[tr["suite"].isin(["gaab", other])]
                feats = feature_columns(sub, prefix)
                if not feats:
                    continue
                X = sub[feats].to_numpy(float)
                y = (sub["suite"] == "gaab").to_numpy(int)
                auc, bacc = _cv_scores(X, y)
                n0, n1 = int((y == 0).sum()), int((y == 1).sum())
                rng, m, eq = np.random.default_rng(0), min(n0, n1), []
                if n0 != n1 and m >= 2:
                    for r in range(reps):
                        idx = np.concatenate(
                            [rng.choice(np.flatnonzero(y == c), m, replace=False) for c in (0, 1)]
                        )
                        eq.append(_cv_scores(X[idx], y[idx], seed=r)[0])
                rows.append(
                    {
                        "alpha": alpha,
                        "features": gname,
                        "vs": other,
                        "n_gaab": n1,
                        "n_other": n0,
                        "auc": auc,
                        "balanced_acc": bacc,
                        "auc_equal_n": float(np.nanmean(eq)) if eq else auc,
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Gradient features and init-scale sensitivity
# --------------------------------------------------------------------------- #
GRAD_SHOW = [
    "grad.log_rel_q50",
    "grad.cv",
    "grad.flat_frac",
    "grad.steep_frac",
    "grad.nn_cos",
    "grad.best_cos",
]


def gradient_table(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["landscape"].isin(["train", "test"])]
    cols = [c for c in GRAD_SHOW if c in sub.columns]
    return sub.groupby(["alpha", "landscape", "suite"])[cols].median().round(3)


def scale_distances(df: pd.DataFrame) -> pd.DataFrame:
    """Per alpha: each suite's centroid distance from GaaB's (train landscape, all features)."""
    out = {}
    for alpha, d in df.groupby("alpha"):
        tr = per_problem(d, "train")
        feats = feature_columns(tr)
        X = zscore(tr[feats].to_numpy(float))
        s = tr["suite"].to_numpy()
        ref = X[s == "gaab"].mean(0)
        out[alpha] = {g: float(np.linalg.norm(X[s == g].mean(0) - ref)) for g in sorted(set(s))}
    return pd.DataFrame(out).round(2).rename(columns=lambda b: f"alpha={b:g}")


def with_alpha(df: pd.DataFrame) -> pd.DataFrame:
    """Tag rows with the init scale ``alpha`` of the sweep they belong to.

    BBOB keeps its own ``[-5, 5]`` region whatever the sweep, so it is measured
    once and its rows join the analysis of every alpha.
    """
    is_bbob = df["family"] == "bbob"
    nn = df[~is_bbob].assign(alpha=lambda d: d["roi_scale"])
    scales = sorted(nn["alpha"].unique()) or [1.0]
    bb = df[is_bbob].drop_duplicates(
        subset=["name", "instance", "dimension", "landscape", "replicate"]
    )
    return pd.concat([nn] + [bb.assign(alpha=a) for a in scales], ignore_index=True)


def report(df: pd.DataFrame) -> str:
    pd.set_option("display.width", 200)
    parts = []
    tt = train_test_table(df)
    if not tt.empty:
        parts += [
            "== Train vs test landscape (per problem medians) ==",
            "spearman_f: rank corr. of train and test f at the shared points; "
            "grad_cos: mean cosine of their gradients;",
            "grad_cos_neg: fraction of points where they point opposite ways; "
            "feat_dist: train->test distance in z-scored feature space.",
            tt.round(3).to_string(index=False),
            "",
        ]
    groups = {
        "ela": tuple(f"{s}" for s in ("ela_distr", "pca", "nbc", "disp", "ic")),
        "grad": ("grad.",),
        "all": None,
    }
    sep = separability(df, groups)
    if not sep.empty:
        parts += [
            "== Separability: GaaB vs each suite (train landscape, logistic regression, "
            "class-balanced CV) ==",
            sep.round(3).to_string(index=False),
            "",
        ]
    parts += ["== Gradient features (medians) ==", gradient_table(df).to_string(), ""]
    if df["alpha"].nunique() > 1:
        parts += [
            "== Init-scale sensitivity: centroid distance from GaaB (sd units) ==",
            scale_distances(df).to_string(),
            "",
        ]
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--gaab-suite", default="suites/grokking_v1_robust.json")
    ap.add_argument("--gaab-sample", type=int, default=8)
    ap.add_argument("--suites", nargs="+", default=list(MAIN_SUITES), choices=ALL_SUITES)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--control-sample", type=int, default=None)
    ap.add_argument("--reference-suite", default="suites/grokking_v1.json")
    ap.add_argument("--parity-suite", default="suites/parity_v1.json")
    ap.add_argument("--bbob-instances", type=int, default=None)
    ap.add_argument(
        "--roi-scales",
        type=float,
        nargs="+",
        default=[1.0],
        help="alpha: NN region of interest = init distribution x alpha (BBOB: [-5,5])",
    )
    ap.add_argument("--points-per-dim", type=int, default=30)
    ap.add_argument("--reps", type=int, default=1, help="design replicates per problem")
    ap.add_argument(
        "--sets", nargs="*", default=list(DEFAULT_SETS), help="ELA sets; empty = gradient only"
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default="results/train_test")
    ap.add_argument("--report-only", action="store_true", help="re-analyse features.csv")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        entries = build_comparison(
            args.gaab_suite,
            args.gaab_sample,
            suites=args.suites,
            sample=args.sample,
            control_sample=args.control_sample,
            reference_suite=args.reference_suite,
            parity_suite=args.parity_suite,
            bbob_instances=args.bbob_instances,
        )
        payloads = [
            (e, r, args.points_per_dim, args.seed, tuple(args.sets), alpha)
            for k, alpha in enumerate(args.roi_scales)
            for e in entries
            if k == 0 or e.family != "bbob"  # BBOB ignores alpha: measure once
            for r in range(args.reps)
        ]
        rows = []
        for k, res in enumerate(map_unordered(measure, payloads, args.jobs), start=1):
            rows += res
            r0 = res[0]
            print(
                f"[{k:>4}/{len(payloads)}] {r0['suite']:<12} {r0['name'][:44]:<44} "
                f"d={r0['dimension']} {r0['region']} alpha={r0['roi_scale']:g}",
                flush=True,
            )
        pd.DataFrame(rows).to_csv(out / "features.csv", index=False)
    df = with_alpha(pd.read_csv(out / "features.csv"))
    text = report(df)
    (out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
