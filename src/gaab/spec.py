"""``ProblemSpec``: one point in the benchmark family, before instancing."""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass, replace
from typing import Any

from gaab.data import is_prime
from gaab.model import ModelConfig, n_parameters


@dataclass(frozen=True)
class ProblemSpec:
    """A point in the benchmark family: one landscape, before instancing.

    The IOH *instance* id is deliberately not part of the spec -- it selects
    which pairs are held out and how the reference init is drawn, which is
    exactly the role instances play for BBOB.
    """

    p: int = 11
    embed_dim: int = 8
    hidden_dim: int = 32
    rank: int | None = None
    reg_strength: float = 0.0
    train_frac: float = 0.5
    op: str = "add"
    activation: str = "relu"
    rank_targets: tuple[str, ...] = ("W1",)
    projection_dim: int | None = None
    lb: float = -10.0  # nominal box: IOH/bench-atlas metadata only, never clipped to
    ub: float = 10.0
    problem_id: int | None = None

    def __post_init__(self) -> None:
        if not is_prime(self.p):
            raise ValueError(f"p must be prime, got {self.p}.")
        if self.ub <= self.lb:
            raise ValueError("ub must exceed lb.")
        if self.projection_dim is not None and self.projection_dim < 1:
            raise ValueError("projection_dim must be >= 1 or None.")

    @property
    def model_config(self) -> ModelConfig:
        return ModelConfig(
            p=self.p,
            embed_dim=self.embed_dim,
            hidden_dim=self.hidden_dim,
            rank=self.rank,
            activation=self.activation,
            rank_targets=tuple(self.rank_targets),
        )

    @property
    def n_variables(self) -> int:
        if self.projection_dim is not None:
            return int(self.projection_dim)
        return n_parameters(self.model_config)

    @property
    def model_n_variables(self) -> int:
        """The underlying network's parameter count (before any projection)."""
        return n_parameters(self.model_config)

    @property
    def name(self) -> str:
        # The *targets* are part of the identity: a rank-4 W1 and a rank-4
        # W1+W2 are different landscapes with different dimensions.
        rank = "full" if self.rank is None else f"{self.rank}{''.join(self.rank_targets)}"
        proj = "" if self.projection_dim is None else f"_proj{self.projection_dim}"
        return (
            f"GaaB_{self.op}_p{self.p}_e{self.embed_dim}_h{self.hidden_dim}"
            f"_r{rank}_reg{self.reg_strength:g}_tf{self.train_frac:g}{proj}"
        )

    @property
    def stable_id(self) -> int:
        """Deterministic small integer id, stable across processes.

        ``hash()`` is salted per interpreter, so CRC32 of the name is used
        instead -- results CSVs from separate runs have to line up.
        """
        if self.problem_id is not None:
            return int(self.problem_id)
        return 1 + int(zlib.crc32(self.name.encode())) % 900_000

    def with_id(self, problem_id: int) -> ProblemSpec:
        return replace(self, problem_id=problem_id)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["name"] = self.name
        d["n_variables"] = self.n_variables
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProblemSpec:
        fields = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in d.items() if k in fields}
        if "rank_targets" in kwargs:  # JSON round-trips tuples as lists
            kwargs["rank_targets"] = tuple(kwargs["rank_targets"])
        return cls(**kwargs)
