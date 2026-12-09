"""Shared look for every figure: palette, series colours/markers, rcParams, panel helpers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# Categorical slots, in the fixed order of the reference palette.  Assigned by
# sorted optimizer name so identity never depends on which subset is plotted.
PALETTE: tuple[str, ...] = (
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
)
OTHER = "#6f6e69"

#: Display priority for hue assignment.  Hues are scarce (eight slots), so they
#: go to the series a reader is actually comparing: the gradient reference, then
#: the CMA family, then the population methods.  Anything past the eighth slot
#: -- by default the trivial random-search floor, which plots as a flat line --
#: takes the neutral "other" grey.  Unknown solvers sort alphabetically after
#: these, so a user's own method still gets a stable colour.
SERIES_ORDER: tuple[str, ...] = (
    "adam",
    "lm_cma_es",
    "lm_ma_es",
    "sep_cma_es",
    "cma_es",
    "pso",
    "de",
    "local_random_search",
    "random_search",
)

#: Distinct markers double as secondary encoding wherever the all-pairs colour
#: gate applies (scatter) or where print/CVD readers need a second channel.
MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#8a8983"
SURFACE = "#fcfcfb"
GRID = "#e3e2dd"


def _style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "lines.linewidth": 1.8,
            "font.size": 9,
        }
    )


def _ordered(names: Sequence[str]) -> list[str]:
    """Known solvers in display priority, then anything else alphabetically."""
    rank = {name: i for i, name in enumerate(SERIES_ORDER)}
    return sorted(dict.fromkeys(names), key=lambda n: (rank.get(n, len(rank)), n))


def color_map(names: Sequence[str]) -> dict[str, str]:
    """Fixed hue per optimizer; series past the eighth take the neutral grey."""
    return {
        name: (PALETTE[i] if i < len(PALETTE) else OTHER) for i, name in enumerate(_ordered(names))
    }


def marker_map(names: Sequence[str]) -> dict[str, str]:
    return {name: MARKERS[i % len(MARKERS)] for i, name in enumerate(_ordered(names))}


def _grid_shape(n: int, max_cols: int = 3) -> tuple[int, int]:
    cols = min(max_cols, max(n, 1))
    rows = int(np.ceil(n / cols))
    return rows, cols


def _label_last_point(ax, x, y, label, dy: float = 0.0) -> None:
    """Direct label at the end of a line, so identity is not colour-alone."""
    if len(x) == 0:
        return
    ax.annotate(
        label,
        xy=(x[-1], y[-1]),
        xytext=(3, dy),
        textcoords="offset points",
        color=TEXT_SECONDARY,
        fontsize=7.5,
        va="center",
        clip_on=False,
    )


def _median_curves(curves, problem: str, value: str):
    """Median across instances and repetitions, per optimizer."""
    sub = curves[curves["problem"] == problem]
    grouped = sub.groupby(["optimizer", "evaluations"])[value]
    med = grouped.median().reset_index()
    lo = grouped.quantile(0.25).reset_index().rename(columns={value: "lo"})
    hi = grouped.quantile(0.75).reset_index().rename(columns={value: "hi"})
    return med.merge(lo, on=["optimizer", "evaluations"]).merge(hi, on=["optimizer", "evaluations"])


def _problem_order(curves, max_problems: int) -> list[str]:
    """Show the hardest-to-reach problems first; they separate optimizers most."""
    order = curves.groupby("problem")["n_variables"].first().sort_values().index.tolist()
    return order[:max_problems]


def _panel_title(name: str) -> str:
    return name.replace("GaaB_add_", "").replace("_", " ")
