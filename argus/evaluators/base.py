"""The evaluator interface and result record.

Why this module exists: replay, reporting and judge meta-evaluation need to run *any* evaluator on
*any* stored trajectory and store the output next to it. ``evaluator_id`` includes a version, so a
changed evaluator writes new results instead of overwriting old ones (run artifacts are immutable).

Evaluators receive an optional gateway for judge calls. During replay that gateway forbids
``agent_backbone`` and ``user_sim`` roles, so replay can never trigger new agent calls.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from argus.core.trajectory import Trajectory
from argus.gateway.client import Gateway


class EvalResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    evaluator_id: str
    trajectory_id: str
    passed: bool | None = None  # None = not applicable / Unknown
    score: float | None = None
    metrics: dict[str, JsonValue] = Field(default_factory=dict)
    problems: list[str] = Field(default_factory=list)
    cited_step_ids: list[str] = Field(default_factory=list)


@runtime_checkable
class Evaluator(Protocol):
    @property
    def evaluator_id(self) -> str:
        """Stable ID including a version, e.g. ``integrity@1``."""
        ...

    async def evaluate(self, trajectory: Trajectory, *, gateway: Gateway | None = None) -> EvalResult: ...
