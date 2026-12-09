"""Figures for comparing optimizers on the grokking suite.

Five figures, each answering one question:

``convergence.png``     how fast does the objective fall?
``generalization.png``  does the incumbent ever generalize, and when?
``grokking_gap.png``    the classic grokking picture -- train fit early, test
                        accuracy much later -- drawn per optimizer.
``aocc.png``            anytime performance, aggregated.
``ert.png``             expected running time to a generalization target,
                        against problem dimension.
``ecdf.png``            fraction of (run, target) pairs solved by each budget.

Colors come from a pre-validated categorical palette, assigned to optimizers in
a fixed order so a series keeps its hue across every figure (and across a rerun
with a different subset of optimizers).  Every figure has a CSV beside it, which
is also the accessible table view for the three light-mode hues that sit below
3:1 contrast.
"""

from __future__ import annotations

import os

from gaab.plots.curves import plot_convergence, plot_ecdf, plot_generalization, plot_grokking_gap
from gaab.plots.style import MARKERS, OTHER, PALETTE, SERIES_ORDER, color_map, marker_map
from gaab.plots.summary import plot_aocc, plot_ert, plot_screening


def make_all(
    runs,
    curves,
    ert_df,
    out_dir: str,
    screening_summary=None,
    ert_target: float | None = None,
) -> list[str]:
    """Render every figure into ``out_dir``; returns the paths written."""
    os.makedirs(out_dir, exist_ok=True)
    paths = [
        plot_convergence(curves, os.path.join(out_dir, "convergence.png")),
        plot_generalization(curves, os.path.join(out_dir, "generalization.png")),
        plot_grokking_gap(curves, os.path.join(out_dir, "grokking_gap.png")),
        plot_aocc(runs, os.path.join(out_dir, "aocc.png")),
        plot_ecdf(curves, os.path.join(out_dir, "ecdf.png")),
    ]
    if ert_df is not None and len(ert_df):
        paths.append(plot_ert(ert_df, os.path.join(out_dir, "ert.png"), target=ert_target))
    if screening_summary is not None and len(screening_summary):
        paths.append(plot_screening(screening_summary, os.path.join(out_dir, "screening.png")))
    return paths


__all__ = [
    "MARKERS",
    "OTHER",
    "PALETTE",
    "SERIES_ORDER",
    "color_map",
    "make_all",
    "marker_map",
    "plot_aocc",
    "plot_convergence",
    "plot_ecdf",
    "plot_ert",
    "plot_generalization",
    "plot_grokking_gap",
    "plot_screening",
]
