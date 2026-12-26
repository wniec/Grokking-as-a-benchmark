"""Aggregate figures: AOCC, and ERT against dimension."""

from __future__ import annotations

import numpy as np

from gaab.plots.style import (
    SURFACE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _ordered,
    _style,
    color_map,
    marker_map,
)


def plot_aocc(runs, out_path: str):
    """Anytime performance: AOCC on the objective, and on test accuracy."""
    import matplotlib.pyplot as plt

    _style()
    colors = color_map(runs["optimizer"].unique())
    order = (
        runs.groupby("optimizer")["aocc_objective"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    for ax, column, title in zip(
        axes,
        ["aocc_objective", "aocc_test_accuracy"],
        ["AOCC (objective, log-scaled)", "AOCC (test accuracy)"],
    ):
        means = [runs.loc[runs["optimizer"] == o, column].mean() for o in order]
        y = np.arange(len(order))
        # Rounded data-ends anchored to the baseline; a 2px surface gap between
        # neighbouring bars comes from the bar height vs. spacing.
        ax.barh(y, means, height=0.62, color=[colors[o] for o in order])
        for yi, o in zip(y, order):
            vals = runs.loc[runs["optimizer"] == o, column].to_numpy()
            ax.scatter(
                vals,
                np.full_like(vals, yi, dtype=float),
                s=9,
                color=SURFACE,
                edgecolor=colors[o],
                linewidth=0.8,
                zorder=3,
                alpha=0.75,
            )
        # Park the value at the right edge: printed at the bar end it collides
        # with the per-run scatter that overhangs the mean.
        limit = max(1.0, float(np.max([np.max(runs[column]), *means])) * 1.12)
        for yi, v in zip(y, means):
            ax.annotate(
                f"{v:.3f}",
                xy=(limit, yi),
                xytext=(-2, 0),
                textcoords="offset points",
                va="center",
                ha="right",
                fontsize=8,
                color=TEXT_SECONDARY,
            )
        ax.set_yticks(y, order, color=TEXT_PRIMARY)
        ax.invert_yaxis()
        ax.set_xlim(0, limit)
        ax.set_xlabel("higher is better")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)

    fig.suptitle(
        "Anytime performance over the suite",
        x=0.01,
        ha="left",
        fontsize=12,
        color=TEXT_PRIMARY,
        weight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_ert(ert_df, out_path: str, target: float | None = None):
    """ERT to a generalization target, against problem dimension.

    Runs that never reach the target have infinite ERT; they are drawn as open
    markers pinned above the axis rather than dropped, because "never solved"
    is the most important thing this figure has to say.
    """
    import matplotlib.pyplot as plt

    _style()
    if target is None:
        # The hardest target anybody reached, else the easiest one available.
        reached = ert_df[np.isfinite(ert_df["ert"])]
        pool = reached if len(reached) else ert_df
        target = float(pool["target_test_accuracy"].max())
    sub = ert_df[np.isclose(ert_df["target_test_accuracy"], target)].copy()
    colors = color_map(ert_df["optimizer"].unique())
    markers = marker_map(ert_df["optimizer"].unique())

    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    finite = sub[np.isfinite(sub["ert"])]
    floor = float(finite["ert"].min()) if len(finite) else 1.0
    ceiling = float(finite["ert"].max()) * 2.5 if len(finite) else float(sub["budget"].max())

    optimizers = _ordered(sub["optimizer"].unique())
    for opt in optimizers:
        g = sub[sub["optimizer"] == opt]
        ok = np.isfinite(g["ert"])
        # Points only: several problems share a dimension, so a connecting line
        # would draw a trend that the x-axis does not support.
        ax.scatter(
            g.loc[ok, "n_variables"],
            g.loc[ok, "ert"],
            color=colors[opt],
            marker=markers[opt],
            s=46,
            edgecolor=SURFACE,
            linewidth=0.8,
            label=opt,
            zorder=3,
        )

    # Everything that never reached the target goes in a banded strip above the
    # data, one row per optimizer, so a total failure stays readable instead of
    # collapsing into one overplotted line.
    ax.axhline(ceiling, color=TEXT_MUTED, lw=0.9, ls=(0, (2, 3)))
    for k, opt in enumerate(optimizers):
        g = sub[(sub["optimizer"] == opt) & ~np.isfinite(sub["ert"])]
        if not len(g):
            continue
        row = ceiling * (1.55 ** (k + 1))
        ax.scatter(
            g["n_variables"],
            np.full(len(g), row),
            facecolor="none",
            edgecolor=colors[opt],
            marker=markers[opt],
            s=44,
            linewidth=1.2,
        )
        ax.annotate(
            f"{opt} — never reached ({len(g)})",
            xy=(1.0, row),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
            color=TEXT_SECONDARY,
            annotation_clip=False,
        )
    ax.set_ylim(floor / 1.6, ceiling * 1.55 ** (len(optimizers) + 0.7))

    ax.set_yscale("log")
    ax.set_xlabel("search-space dimension (number of network parameters)")
    ax.set_ylabel(f"ERT to test accuracy >= {target:g}  (evaluations, lower is better)")
    ax.set_title(
        f"Expected running time to generalize (target {target:g})",
        loc="left",
        fontsize=12,
        color=TEXT_PRIMARY,
    )
    # The never-reached labels take the right quarter of the figure, so the
    # legend has to fit inside the narrowed axes.
    ax.legend(ncol=2 if len(optimizers) > 4 else 1, loc="lower left")
    fig.tight_layout(rect=(0, 0, 0.78, 1))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
