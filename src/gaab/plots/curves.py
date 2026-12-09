"""Per-problem curve figures: convergence, generalization, grokking gap, ECDF."""

from __future__ import annotations

import numpy as np

from gaab.plots.style import (
    TEXT_MUTED,
    TEXT_PRIMARY,
    _grid_shape,
    _label_last_point,
    _median_curves,
    _ordered,
    _panel_title,
    _problem_order,
    _style,
    color_map,
)


def plot_convergence(curves, out_path: str, max_problems: int = 9, log_y: bool = True):
    """Median best-so-far objective per optimizer, one panel per problem."""
    import matplotlib.pyplot as plt

    _style()
    problems = _problem_order(curves, max_problems)
    rows, cols = _grid_shape(len(problems))
    fig, axes = plt.subplots(rows, cols, figsize=(4.1 * cols, 3.0 * rows), squeeze=False)
    colors = color_map(curves["optimizer"].unique())

    for ax, problem in zip(axes.ravel(), problems):
        med = _median_curves(curves, problem, "objective")
        for opt, g in med.groupby("optimizer"):
            ax.plot(g["evaluations"], g["objective"], color=colors[opt], label=opt)
            ax.fill_between(g["evaluations"], g["lo"], g["hi"], color=colors[opt], alpha=0.12, lw=0)
        ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        n = int(curves.loc[curves["problem"] == problem, "n_variables"].iloc[0])
        ax.set_title(f"{_panel_title(problem)}  (n={n})", loc="left")
        ax.set_xlabel("function evaluations")
        ax.set_ylabel("best-so-far objective")
    for ax in axes.ravel()[len(problems) :]:
        ax.set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6))
    fig.suptitle(
        "Convergence on the objective the optimizer actually minimizes",
        x=0.01,
        ha="left",
        fontsize=12,
        color=TEXT_PRIMARY,
        weight="bold",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_generalization(curves, out_path: str, max_problems: int = 9):
    """Test accuracy of the incumbent -- the quantity no optimizer optimizes."""
    import matplotlib.pyplot as plt

    _style()
    problems = _problem_order(curves, max_problems)
    rows, cols = _grid_shape(len(problems))
    fig, axes = plt.subplots(rows, cols, figsize=(4.1 * cols, 3.0 * rows), squeeze=False)
    colors = color_map(curves["optimizer"].unique())

    for ax, problem in zip(axes.ravel(), problems):
        med = _median_curves(curves, problem, "test_accuracy")
        for opt, g in med.groupby("optimizer"):
            ax.plot(g["evaluations"], g["test_accuracy"], color=colors[opt], label=opt)
        ax.axhline(0.95, color=TEXT_MUTED, lw=0.9, ls=(0, (4, 3)))
        ax.annotate(
            "grokked (95%)",
            xy=(1, 0.95),
            xytext=(2, 3),
            textcoords="offset points",
            color=TEXT_MUTED,
            fontsize=7.5,
        )
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        n = int(curves.loc[curves["problem"] == problem, "n_variables"].iloc[0])
        ax.set_title(f"{_panel_title(problem)}  (n={n})", loc="left")
        ax.set_xlabel("function evaluations")
        ax.set_ylabel("test accuracy of incumbent")
    for ax in axes.ravel()[len(problems) :]:
        ax.set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6))
    fig.suptitle(
        "Generalization: held-out accuracy never enters the objective",
        x=0.01,
        ha="left",
        fontsize=12,
        color=TEXT_PRIMARY,
        weight="bold",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_grokking_gap(curves, out_path: str, max_optimizers: int | None = None):
    """Train vs test accuracy per optimizer, pooled over problems.

    The gap between the two lines *is* grokking: the left line is when the
    optimizer fits, the right one is when it understands.
    """
    import matplotlib.pyplot as plt

    _style()
    optimizers = _ordered(curves["optimizer"].unique())
    if max_optimizers is not None:
        optimizers = optimizers[:max_optimizers]
    rows, cols = _grid_shape(len(optimizers))
    fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 2.9 * rows), squeeze=False)
    colors = color_map(curves["optimizer"].unique())

    for ax, opt in zip(axes.ravel(), optimizers):
        sub = curves[curves["optimizer"] == opt]
        med = sub.groupby("evaluations")[["train_accuracy", "test_accuracy"]].median()
        ax.plot(med.index, med["train_accuracy"], color=colors[opt], ls=(0, (4, 2)))
        ax.plot(med.index, med["test_accuracy"], color=colors[opt])
        # Nudge the two labels apart: on an optimizer that never learns
        # anything the curves coincide exactly.
        gap = abs(med["train_accuracy"].iloc[-1] - med["test_accuracy"].iloc[-1])
        offset = 0.0 if gap > 0.05 else 5.0
        _label_last_point(ax, med.index.values, med["train_accuracy"].values, "train", offset)
        _label_last_point(ax, med.index.values, med["test_accuracy"].values, "test", -offset)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_title(opt, loc="left")
        ax.set_xlabel("function evaluations")
        ax.set_ylabel("median accuracy")
    for ax in axes.ravel()[len(optimizers) :]:
        ax.set_visible(False)

    fig.suptitle(
        "The grokking gap: dashed = train, solid = held-out (median over the suite)",
        x=0.01,
        ha="left",
        fontsize=12,
        color=TEXT_PRIMARY,
        weight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_ecdf(curves, out_path: str, n_targets: int = 12):
    """Fraction of (run, objective-target) pairs solved by a given budget."""
    import matplotlib.pyplot as plt

    _style()
    colors = color_map(curves["optimizer"].unique())
    hi = float(curves["objective"].quantile(0.95))
    lo = max(float(curves["objective"].min()), 1e-3)
    targets = np.geomspace(hi, lo, n_targets)

    optimizers = _ordered(curves["optimizer"].unique())
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for opt, g in curves.groupby("optimizer"):
        pivot = g.pivot_table(
            index="evaluations",
            columns=["problem", "instance", "run"],
            values="objective",
        )
        # Cumulative-best is already encoded in the incumbent curve.
        frac = np.array([(pivot.to_numpy() <= t).mean(axis=1) for t in targets]).mean(axis=0)
        ax.plot(pivot.index.to_numpy(), frac, color=colors[opt], label=opt)
        if len(optimizers) <= 4:
            # Past four series the end-of-line labels collide with each other;
            # the legend carries identity on its own from there.
            _label_last_point(ax, pivot.index.to_numpy(), frac, opt)

    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("function evaluations")
    ax.set_ylabel("fraction of (run, target) pairs solved")
    ax.set_title(
        "Empirical cumulative distribution over objective targets",
        loc="left",
        fontsize=12,
        color=TEXT_PRIMARY,
    )
    ax.legend(ncol=min(len(optimizers), 4), loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
