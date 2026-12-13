"""Train and test landscapes of a comparison entry, measured on a shared design.

Malan & Munoz (GECCO '25) analyse a neural-network training problem twice: on
the training loss (what an optimizer sees) and on the *test* loss over the same
weights, and measure how far apart the two land in feature space.  For GaaB
this is the thesis in landscape form -- the optimizer minimizes the train
landscape while generalization lives on the test landscape -- so we do the
same for every differentiable suite:

* ``train``  the suite's objective, exactly as benchmarked;
* ``test``   the same objective form (data loss + the same regularizer) on the
             held-out split, so the two differ *only* in the data.

BBOB has no test split; it gets the ``train`` landscape only, with
finite-difference gradients.

**Region of interest.**  The NN problems are unconstrained (no box); their
region of interest is the network's initialization distribution
``N(0, diag((alpha * init_std)**2))`` -- ``alpha`` is the Omnigrok
init-scale knob, 1 by default.  BBOB keeps its standard region of interest,
uniform on ``[-5, 5]^d``.

**Shared design.**  Every problem of dimension ``d`` (all suites, train and
test) is built from the *same* scrambled-Sobol points ``u in [0,1]^d``:
``c = Phi^{-1}(u)`` (standard normal) for an NN problem, ``c = (u - 1/2) sqrt(12)``
(unit-variance uniform) for BBOB, and ``x = center + scale * c``.  ELA and the
gradient features are computed in the unit-variance coordinates ``c`` with
z-scored ``f``, so neither the sample, nor the size of the region, nor the scale
of ``f`` can show up as a suite difference.  (What remains, by construction, is
the *shape* of the region: Gaussian for networks, uniform for BBOB.)
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from gaab.comparison.entry import Entry

#: Columns of a feature row that identify it rather than describe the landscape.
ID_COLUMNS = (
    "suite",
    "family",
    "name",
    "function",
    "instance",
    "dimension",
    "region",
    "roi_scale",
    "landscape",
    "replicate",
    "n_points",
)

#: BBOB's standard region of interest.
BBOB_BOX = 5.0


@dataclass
class Landscape:
    """One scalar landscape with a value-and-gradient oracle and its region of interest.

    ``x = center + scale * c`` maps unit-variance design coordinates ``c`` to the
    native ones; ``region`` says how ``c`` is distributed (``"init"``: standard
    normal, ``"uniform"``: uniform with unit variance).
    """

    f_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]]
    scale: np.ndarray
    region: str = "init"
    center: float = 0.0
    exact_gradient: bool = True

    def coordinates(self, U: np.ndarray) -> np.ndarray:
        """Unit-box design points -> this region's unit-variance coordinates."""
        if self.region == "uniform":
            return (U - 0.5) * np.sqrt(12.0)
        from scipy.special import ndtri

        eps = 1e-12  # Sobol can return exactly 0
        return ndtri(np.clip(U, eps, 1.0 - eps))

    def to_native(self, C: np.ndarray) -> np.ndarray:
        return self.center + C * self.scale


def _init_scale(obj, alpha: float) -> np.ndarray:
    return float(alpha) * np.asarray(obj.init_std(), dtype=float)


def _gaab_landscapes(entry: Entry, alpha: float) -> dict[str, Landscape]:
    from gaab.data import make_dataset
    from gaab.objective import GrokkingObjective

    spec = entry.spec
    if spec.projection_dim is not None:
        raise ValueError("train/test landscapes are defined on the native GaaB weights")
    data = make_dataset(p=spec.p, op=spec.op, train_frac=spec.train_frac, seed=int(entry.instance))
    swapped = replace(
        data,
        train_a=data.test_a,
        train_b=data.test_b,
        train_y=data.test_y,
        test_a=data.train_a,
        test_b=data.train_b,
        test_y=data.train_y,
    )
    train = GrokkingObjective(spec.model_config, data, reg_strength=spec.reg_strength)
    test = GrokkingObjective(spec.model_config, swapped, reg_strength=spec.reg_strength)
    scale = _init_scale(train, alpha)
    return {
        "train": Landscape(train.loss_and_grad, scale),
        "test": Landscape(test.loss_and_grad, scale),
    }


def _mlp_landscapes(entry: Entry, alpha: float) -> dict[str, Landscape]:
    from gaab.mlp_bench import MLP, SplitData

    train = entry.spec.build(entry.instance)
    scale = _init_scale(train, alpha)
    d = train.data
    out = {"train": Landscape(train.loss_and_grad, scale)}
    if len(d.y_test):
        test = MLP(
            SplitData(d.X_test, d.y_test, d.X_train, d.y_train),
            hidden_dim=train.hidden_dim,
            n_out=train.n_out,
            activation=train.activation,
            task=train.task,
            reg_strength=train.reg_strength,
        )
        out["test"] = Landscape(test.loss_and_grad, scale)
    return out


def _bbob_landscapes(entry: Entry) -> dict[str, Landscape]:
    from gaab.ela import bbob_problem
    from gaab.gradfeat import fd_gradients

    problem = bbob_problem(int(entry.fid), entry.target_dim, int(entry.instance))

    def f_and_grad(x):
        x = np.asarray(x, dtype=float)
        g = fd_gradients(lambda z: float(problem(z)), x[None], 2 * BBOB_BOX)[0]
        return float(problem(x)), g

    scale = np.full(entry.target_dim, 2 * BBOB_BOX / np.sqrt(12.0))
    return {"train": Landscape(f_and_grad, scale, region="uniform", exact_gradient=False)}


def landscapes(entry: Entry, alpha: float = 1.0) -> dict[str, Landscape]:
    """``{"train": ..., "test": ...}`` for an entry (BBOB: ``train`` only).

    ``alpha`` scales the NN region of interest (the init distribution); BBOB's
    region is fixed.
    """
    if entry.family == "bbob":
        return _bbob_landscapes(entry)
    if entry.family == "gaab":
        return _gaab_landscapes(entry, alpha)
    return _mlp_landscapes(entry, alpha)


def shared_design(dimension: int, n: int, replicate: int, global_seed: int = 42) -> np.ndarray:
    """The unit-box points every problem of this dimension is built from.

    Depends only on ``(global_seed, dimension, replicate)``: two problems of the
    same dimension -- whatever their suite -- see exactly the same sample.
    """
    from scipy.stats import qmc

    seed = np.random.SeedSequence([global_seed, int(dimension), int(replicate)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # n not a power of two: balance warning only
        return qmc.Sobol(int(dimension), scramble=True, seed=np.random.default_rng(seed)).random(n)


def _evaluate(land: Landscape, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Values and native-coordinate gradients at design coordinates ``C``."""
    ys, gs = zip(*(land.f_and_grad(x) for x in land.to_native(C)))
    return np.asarray(ys, dtype=float), np.asarray(gs, dtype=float)


def measure(payload: tuple[Any, ...]) -> list[dict[str, Any]]:
    """ELA + gradient features of each landscape of one entry, plus train/test alignment.

    ``payload = (entry, replicate, points_per_dim, global_seed, ela_sets[, alpha])``;
    an empty ``ela_sets`` skips ELA (gradient features only), ``alpha`` (default 1)
    scales the NN region of interest.  Returns one row per landscape and, when
    there is a test landscape, an ``alignment`` row.
    """
    from gaab.gradfeat import gradient_features, train_test_alignment

    entry, rep, ppd, global_seed, sets, *rest = payload
    alpha = float(rest[0]) if rest else 1.0
    U = shared_design(entry.dimension, ppd * entry.dimension, rep, global_seed)
    base = {
        "suite": entry.suite,
        "family": entry.family,
        "name": entry.row()["name"],
        "function": entry.function,
        "instance": entry.instance,
        "dimension": entry.dimension,
        "replicate": rep,
        "n_points": len(U),
    }
    rows, evaluated = [], {}
    for kind, land in landscapes(entry, alpha).items():
        C = land.coordinates(U)
        y, G = _evaluate(land, C)
        Gc = G * land.scale  # chain rule: gradients in the design coordinates
        evaluated[kind] = (y, Gc)
        region = {"region": land.region, "roi_scale": alpha if land.region == "init" else np.nan}
        row = {**base, **region, "landscape": kind}
        row["f_finite_frac"] = float(np.isfinite(y).mean())
        ok = np.isfinite(y) & np.all(np.isfinite(Gc), axis=1)
        Co, yo, Go = C[ok], y[ok], Gc[ok]
        row.update(gradient_features(Co, yo, Go))
        if sets:
            from gaab.ela import sample_features

            z = (yo - yo.mean()) / (yo.std() or 1.0)
            seed = int(
                np.random.SeedSequence([global_seed, entry.dimension, rep, 7]).generate_state(1)[0]
            )
            row.update(sample_features(Co, z, sets=tuple(sets), seed=seed))
        rows.append(row)
    if "test" in evaluated:
        (yt, Gt), (ys, Gs) = evaluated["train"], evaluated["test"]
        ok = np.isfinite(yt) & np.isfinite(ys)
        rows.append(
            {
                **base,
                "region": rows[0]["region"],
                "roi_scale": rows[0]["roi_scale"],
                "landscape": "alignment",
                **train_test_alignment(yt[ok], ys[ok], Gt[ok], Gs[ok]),
            }
        )
    return rows
