"""The benchmark family: full-factorial suites over networks and lambda.

Nothing is screened.  A suite is every combination of its preset's axes, so no
optimizer's success decides what is in it, and grokking is a measured outcome
rather than an entry condition.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

from gaab.problem import GrokkingSuite, ProblemSpec

#: The parameter ceiling: full-covariance CMA-ES stays cheap below it.
DEFAULT_MAX_VARIABLES = 200

#: Regularization levels, shared by the presets so that their results line up.
#: 0 is the no-regularization baseline: f is then not coercive (cross-entropy
#: can approach 0 as the weights grow).
LAMBDAS = (0.0, 0.001, 0.1, 0.5, 1.0, 2.0)

#: Suite presets.  Only full-rank weights, one train split for every p.
PRESETS: dict[str, dict[str, Any]] = {
    # The exploratory suite: 9 networks, splits 1-3.
    "lambda": {
        "p": (7, 11, 13),
        "shape": ((2, 6), (2, 8), (3, 6)),
        "reg_strength": LAMBDAS,
        "train_frac": (0.8,),
        "instances": (1, 2, 3),
    },
    # Confirmation of what ``lambda`` suggested, on 12 networks and 3 splits it
    # does not contain.
    "lambda_confirm": {
        "p": (7, 11, 13),
        "shape": ((2, 7), (3, 5), (3, 7), (4, 5)),
        "reg_strength": LAMBDAS,
        "train_frac": (0.8,),
        "instances": (4, 5, 6),
    },
}

_AXES = ("p", "shape", "reg_strength", "train_frac")


def candidate_specs(
    preset: str = "lambda",
    op: str = "add",
    activation: str = "quad",
    max_variables: int | None = DEFAULT_MAX_VARIABLES,
    **overrides: Sequence,
) -> list[ProblemSpec]:
    """Enumerate ``preset``; ``overrides`` replace any of its axes.

    ``activation`` defaults to ``quad``: a quadratic activation is the one that
    makes a *small* network grok reliably (Gromov, 2023), and small is what a
    black-box optimizer needs.
    """
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}.")
    if unknown := set(overrides) - set(_AXES):
        raise ValueError(f"Unknown axes {sorted(unknown)}; choose from {_AXES}.")
    axes = {**PRESETS[preset], **overrides}
    specs = [
        ProblemSpec(
            p=p,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            reg_strength=float(reg),
            train_frac=float(train_frac),
            op=op,
            activation=activation,
        )
        for p, (embed_dim, hidden_dim), reg, train_frac in itertools.product(
            *(axes[name] for name in _AXES)
        )
    ]
    if max_variables is not None:
        specs = [s for s in specs if s.n_variables <= max_variables]
    return [s.with_id(i + 1) for i, s in enumerate(specs)]


def candidate_suite(
    preset: str = "lambda", instances: Sequence[int] | None = None, **kwargs
) -> GrokkingSuite:
    """``preset`` as a suite, on its own instances unless others are given."""
    specs = candidate_specs(preset, **kwargs)
    return GrokkingSuite(specs, instances=instances or PRESETS[preset]["instances"])


def load_suite(path: str | None = None, instances: Sequence[int] | None = None) -> GrokkingSuite:
    """Load a suite JSON; with no ``path``, the ``lambda`` preset."""
    suite = GrokkingSuite.load(path) if path else candidate_suite("lambda")
    if instances is not None:
        suite.instances = list(instances)
    return suite
