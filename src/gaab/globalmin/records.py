"""Gate settings, verdicts, and the per-candidate / per-instance result records."""

from __future__ import annotations

from dataclasses import asdict, dataclass

GLOBAL_VERDICTS = (
    "generalizing_global",  # the lowest-f minimum found generalizes -> keep
    "memorizing_global",  # a memorizing minimum attains f <= the best generalizer
    "no_generalizer",  # no candidate generalized at all
)


@dataclass(frozen=True)
class GateSettings:
    """How the candidate pool is built for one ``(spec, instance)`` pair."""

    n_restarts: int = 64
    n_memorizers: int = 4
    scale_lo: float = 0.25
    scale_hi: float = 4.0
    #: init scale for the no-reg interpolators that seed the memorizer descent.
    memorizer_scale: float = 2.0
    train_threshold: float = 0.99
    test_threshold: float = 0.95
    #: how much lower in ``f`` the best generalizer must sit than the best
    #: memorizer to count as the global minimum.  ``0.0`` means "strictly
    #: lower"; a small positive value guards against descent noise.
    margin: float = 0.0
    seed: int = 0


@dataclass
class Candidate:
    """One converged minimum of ``f`` and what it generalized to."""

    source: str  # "restart" or "memorizer"
    scale: float
    objective: float
    train_accuracy: float
    test_accuracy: float
    weight_norm: float
    reg_penalty: float
    finite: bool

    def classify(self, train_threshold: float, test_threshold: float) -> str:
        if not self.finite or self.train_accuracy < train_threshold:
            return "unfit"
        if self.test_accuracy >= test_threshold:
            return "generalizing"
        return "memorizing"


@dataclass
class GlobalMinReport:
    """Global-minimum verdict for one ``(spec, instance)`` pair."""

    problem: str
    problem_id: int
    instance: int
    n_variables: int
    p: int
    rank: int | None
    reg_strength: float
    train_frac: float
    activation: str
    n_candidates: int
    n_generalizing: int
    n_memorizing: int
    best_gen_objective: float
    best_gen_test_accuracy: float
    best_gen_weight_norm: float
    best_mem_objective: float
    best_mem_test_accuracy: float
    best_mem_weight_norm: float
    global_objective: float
    global_generalizes: bool
    margin: float
    verdict: str
    keep: bool

    def as_row(self) -> dict[str, object]:
        return asdict(self)
