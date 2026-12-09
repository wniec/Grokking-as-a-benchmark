"""Cross-suite geometry in ELA-feature space, with the dimension checks fairness needs.

Shared by ``bench_atlas_report.py`` (printed summary) and ``analyze_suites.py``
(figures).  Two safeguards against comparing suites at different dimensions:

* :func:`dimension_table` -- per suite, how its dimensions compare with the
  GaaB problems they are paired with (from ``problems.csv``);
* ``residualize=True`` -- regress every feature on ``log(dimension)`` across all
  problems before measuring distances, so whatever dimension dependence is left
  after matching cannot masquerade as a suite difference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bench_atlas_lib import ELA_META

#: problems.csv key columns that line up with ela.csv / aocc.csv rows.
KEY = ["suite", "function", "instance", "dimension"]


def dimension_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Per suite: count, dimension range, and mismatch to the paired GaaB dimension."""
    g = manifest.groupby("suite")
    table = g.agg(
        n=("dimension", "size"),
        d_min=("dimension", "min"),
        d_median=("dimension", "median"),
        d_max=("dimension", "max"),
        mean_rel_dev=("rel_dev", "mean"),
        max_rel_dev=("rel_dev", "max"),
    )
    return table.round({"mean_rel_dev": 4, "max_rel_dev": 4})


def per_problem(ela: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """One row per problem (median over replicates) and the usable feature columns."""
    feats = [c for c in ela.columns if c not in ELA_META]
    keys = [c for c in KEY if c in ela.columns] + ["problem"]
    pp = ela.groupby(keys)[feats].median().reset_index()
    good = [c for c in feats if pp[c].notna().all() and pp[c].std() > 1e-12]
    return pp, good


def standardized(pp: pd.DataFrame, good: list[str], residualize: bool = False) -> np.ndarray:
    """Feature matrix, z-scored; optionally with the ``log(dimension)`` trend removed."""
    X = pp[good].to_numpy(float)
    if residualize:
        A = np.column_stack([np.ones(len(pp)), np.log(pp["dimension"].to_numpy(float))])
        beta, *_ = np.linalg.lstsq(A, X, rcond=None)
        X = X - A @ beta
    sd = X.std(0)
    return (X - X.mean(0)) / np.where(sd > 1e-12, sd, 1.0)


def distances_from(
    pp: pd.DataFrame, X: np.ndarray, ref: str = "gaab", by: str = "suite"
) -> pd.DataFrame:
    """Each group's centroid distance from ``ref``'s, and its own spread (both in sd)."""
    groups = pp[by].to_numpy()
    if ref not in set(groups):
        raise ValueError(f"reference group {ref!r} not in the data")
    ref_c = X[groups == ref].mean(0)
    rows = []
    for g in sorted(set(groups)):
        Xg = X[groups == g]
        c = Xg.mean(0)
        rows.append(
            {
                by: g,
                "n": len(Xg),
                "dist_from_" + ref: float(np.linalg.norm(c - ref_c)),
                "spread": float(np.mean(np.linalg.norm(Xg - c, axis=1))),
            }
        )
    return pd.DataFrame(rows).set_index(by)


def separation(ela: pd.DataFrame, ref: str = "gaab", by: str = "suite") -> pd.DataFrame:
    """Distances from ``ref`` both raw and after removing the dimension trend."""
    pp, good = per_problem(ela)
    raw = distances_from(pp, standardized(pp, good), ref, by)
    res = distances_from(pp, standardized(pp, good, residualize=True), ref, by)
    raw["dist_dim_removed"] = res["dist_from_" + ref]
    raw.attrs["n_features"] = len(good)
    return raw
