"""Replay: re-run evaluators on stored trajectories, with no new agent calls.

Why this module exists (prompt Phase 1): evaluators change much more often than agent runs, and agent
runs cost scarce free-tier quota. Replay loads trajectories from ``runs/<run_id>/`` (each one is
re-validated, including its content hash), runs the chosen evaluators, and writes results under
``evals/<evaluator_id>/``. If a gateway is passed, replay re-wraps it so ``agent_backbone`` and
``user_sim`` calls raise ``ForbiddenRole``: judges may call LLMs, agents may not.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from argus.core.store import RunStore
from argus.evaluators.base import EvalResult, Evaluator
from argus.gateway.client import Gateway
from argus.gateway.types import Role

REPLAY_FORBIDDEN_ROLES: frozenset[Role] = frozenset({"agent_backbone", "user_sim"})


class ReplayReport(BaseModel):
    run_id: str
    n_trajectories: int
    results: dict[str, list[EvalResult]] = Field(default_factory=dict)  # evaluator_id -> results

    def pass_rate(self, evaluator_id: str) -> float | None:
        rs = [r for r in self.results.get(evaluator_id, []) if r.passed is not None]
        return None if not rs else sum(1 for r in rs if r.passed) / len(rs)


def replay_gateway(gateway: Gateway) -> Gateway:
    """A shallow copy of ``gateway`` that refuses agent and user-simulator calls."""
    g = copy.copy(gateway)
    g.forbidden_roles = gateway.forbidden_roles | REPLAY_FORBIDDEN_ROLES
    return g


async def replay(
    run_dir: str | Path,
    evaluators: Sequence[Evaluator],
    *,
    gateway: Gateway | None = None,
    write: bool = True,
) -> ReplayReport:
    path = Path(run_dir)
    store = RunStore(path.parent, path.name)
    g = replay_gateway(gateway) if gateway is not None else None
    report = ReplayReport(run_id=store.run_id, n_trajectories=0)
    for traj in store.iter_trajectories():
        report.n_trajectories += 1
        assert traj.trajectory_id is not None
        for ev in evaluators:
            result = await ev.evaluate(traj, gateway=g)
            report.results.setdefault(ev.evaluator_id, []).append(result)
            if write:
                store.put_eval(ev.evaluator_id, traj.trajectory_id, result)
    return report
