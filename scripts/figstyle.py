"""Colours and axis helpers shared by the bench-atlas / landscape figure scripts."""

from __future__ import annotations

TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
# dataviz categorical slots (validated); identity also carried by direct labels.
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#008a17"]


def despine(ax, grid="both"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid in ("both", "x"):
        ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    if grid in ("both", "y"):
        ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
