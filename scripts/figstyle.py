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


# Suite identity, shared by every cross-suite figure.  Hues are the validated
# categorical slots of gaab.plots.PALETTE in fixed order (CVD-checked with the
# dataviz validator); three sit below 3:1 contrast, so every suite also gets its
# own marker and every figure ships a CSV table beside it.
SUITE_ORDER = ("gaab", "mnist", "cornn", "tabular", "teacher", "bbob", "parity")
SUITE_COLORS = {
    "gaab": "#2a78d6",
    "mnist": "#eb6834",
    "cornn": "#1baf7a",
    "tabular": "#eda100",
    "teacher": "#e87ba4",
    "bbob": "#008300",
    "parity": "#4a3aa7",
}
SUITE_MARKERS = {
    "gaab": "o",
    "mnist": "D",
    "cornn": "P",
    "tabular": "s",
    "teacher": "v",
    "bbob": "^",
    "parity": "X",
}
SUITE_LABELS = {
    "gaab": "GaaB (grokking)",
    "mnist": "MNIST-MLP",
    "cornn": "CORNN",
    "tabular": "Tabular MLP",
    "teacher": "Teacher-student",
    "bbob": "BBOB",
    "parity": "Sparse parity (grokking)",
}


def family(suite: str) -> str:
    """``gaab-relu`` -> ``gaab``: a control is drawn in its parent suite's colour."""
    return suite.split("-")[0]


def is_control(suite: str) -> bool:
    return "-" in suite
