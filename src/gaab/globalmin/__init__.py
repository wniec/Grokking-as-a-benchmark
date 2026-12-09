"""Keep only problems whose *global* minimum is the generalizing solution.

Screening (``screening.py``) establishes that delayed generalization is
*reachable* on a landscape: the reference optimizer, from one init, groks.  But
the benchmark makes a stronger implicit promise.  An optimizer under test is
scored by how low it drives

    f(theta) = CE_train(theta) + reg * mean(theta ** 2),

and grokking is only a meaningful target if the *lowest* point of ``f`` is the
generalizing one.  If some memorizing solution sits lower in ``f``, then a
perfect optimizer is *rewarded* for not generalizing -- the grokking we observe
is an artifact of the Adam path, not a property of the objective, and the
problem does not belong in the suite.

The global minimum of a non-convex landscape cannot be certified, so it is
approximated by the lowest ``f`` found over a pool of candidate minima:

* a geometric ladder of random restarts.  ``scale`` is the Omnigrok ``alpha =
  w / w0`` knob (``model.initial_theta``): small scales settle in generalizing
  basins, large scales in memorizing ones, so the ladder samples both axes of
  the generalize/memorize dichotomy directly;
* explicitly constructed *min-norm memorizers*: fit the train set with no
  regularization (a high-norm memorizer), then descend the real ``f`` from
  there -- Adam lowers the weight norm while holding the train fit, finding the
  lowest-``f`` point reachable inside the memorizing basin.  This is the
  hardest competitor the generalizing solution can face.

A ``(spec, instance)`` pair is **kept** iff the lowest-``f`` candidate found is
a generalizing one -- equivalently, no memorizing minimum attains ``f`` at or
below the best generalizing minimum (up to ``margin``).
"""

from __future__ import annotations

from gaab.globalmin.gate import (
    assess,
    collect_candidates,
    filter_by_globalmin,
    gate_problem,
    gate_specs,
)
from gaab.globalmin.records import GLOBAL_VERDICTS, Candidate, GateSettings, GlobalMinReport

__all__ = [
    "GLOBAL_VERDICTS",
    "Candidate",
    "GateSettings",
    "GlobalMinReport",
    "assess",
    "collect_candidates",
    "filter_by_globalmin",
    "gate_problem",
    "gate_specs",
]
