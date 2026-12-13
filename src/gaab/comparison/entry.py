"""One problem of the dimension-matched comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gaab.dim_matching import relative_deviation


@dataclass(frozen=True)
class Entry:
    """One problem of the comparison, paired with the GaaB dimension it matches."""

    suite: str
    family: str  # gaab | mnist | cornn | tabular | teacher | bbob
    target_dim: int
    spec: Any = None  # None for bbob
    instance: int = 1
    fid: int | None = None  # bbob function id

    @property
    def dimension(self) -> int:
        return self.target_dim if self.spec is None else int(self.spec.n_variables)

    @property
    def function(self) -> int:
        """The ``ProblemId.function`` bench-atlas files this problem under."""
        return int(self.fid) if self.spec is None else int(self.spec.stable_id)

    @property
    def rel_dev(self) -> float:
        return relative_deviation(self.dimension, self.target_dim)

    def row(self) -> dict[str, Any]:
        spec = self.spec
        return {
            "suite": self.suite,
            "family": self.family,
            "function": self.function,
            "instance": self.instance,
            "dimension": self.dimension,
            "target_dim": self.target_dim,
            "rel_dev": self.rel_dev,
            "name": f"bbob_f{self.fid}" if spec is None else spec.name,
            "activation": getattr(spec, "activation", ""),
            "box": 5.0 if spec is None else float(spec.ub),
            "task": "black-box" if spec is None else _task(self.family),
        }


def _task(family: str) -> str:
    return "regression" if family in ("cornn", "teacher") else "classification"
