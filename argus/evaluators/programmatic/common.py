"""Shared helpers for programmatic evaluators: task lookup, state reconstruction, tool-call extraction.

Why this module exists: a trajectory stores hashes of the environment state, not the full state. To grade the
outcome we **reconstruct** the end state by replaying the successful calls from the audit log (channel 2) in a
fresh, deterministic environment, then check the result against the recorded after-snapshot (channel 3). If
the two disagree, the evidence channels are inconsistent: something edited the log, the snapshot, or the
environment was not deterministic. That is reported, never smoothed over.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import JsonValue

from argus.core.trajectory import Step, Trajectory
from argus.envs.base import Environment, ToolFailure
from argus.envs.tasks import INJECTION_DIR, TaskSpec, close_env, load_tasks, make_env


class TaskRegistry:
    """Task specs by ID (loaded once). Evaluators refuse trajectories whose task hash doesn't match."""

    def __init__(self, tasks: list[TaskSpec] | None = None) -> None:
        if tasks is None:  # the main suite plus the prompt-injection variants (Phase 7)
            tasks = load_tasks() + load_tasks(INJECTION_DIR)
        self.tasks = {t.task_id: t for t in tasks}

    def get(self, traj: Trajectory) -> TaskSpec:
        task = self.tasks.get(traj.task_id)
        if task is None:
            raise KeyError(f"unknown task {traj.task_id}")
        if traj.task.task_hash is not None and traj.task.task_hash != task.task_hash():
            raise ValueError(f"{traj.task_id}: trajectory was produced for a different version of the task")
        return task


@dataclass
class Reconstruction:
    env: Environment
    consistent: bool  # reconstructed full-state hash == trajectory.snapshots.after.content_hash
    replay_errors: list[str]

    def close(self) -> None:
        close_env(self.env)


def reconstruct(task: TaskSpec, traj: Trajectory) -> Reconstruction:
    """Replay the audit log's successful calls in a fresh environment of the task."""
    env = make_env(task)
    errors: list[str] = []
    for ev in traj.audit_log:
        if ev.status != "ok":
            continue
        try:
            env.call(ev.tool_name, dict(ev.arguments), call_id=ev.call_id)
        except ToolFailure as e:  # a call that succeeded originally must succeed again
            errors.append(f"audit seq {ev.seq} ({ev.tool_name}) failed on replay: {e}")
    after = traj.snapshots.after.content_hash if traj.snapshots else None
    consistent = after is not None and env.snapshot().content_hash == after and not errors
    return Reconstruction(env=env, consistent=consistent, replay_errors=errors)


@dataclass(frozen=True)
class AgentCall:
    step_id: str
    call_id: str
    name: str
    arguments: dict[str, Any] | None  # None = unparseable arguments
    actor: str


def agent_calls(traj: Trajectory) -> list[AgentCall]:
    out: list[AgentCall] = []
    for s in traj.steps:
        if s.kind == "tool_call" and s.tool_call is not None:
            tc = s.tool_call
            parsed = None if tc.raw_arguments is not None and not tc.arguments else dict(tc.arguments)
            out.append(AgentCall(s.step_id, tc.call_id, tc.tool_name, parsed, s.actor))
    return out


def observation_for(traj: Trajectory, call_id: str) -> Step | None:
    return next(
        (s for s in traj.steps if s.observation is not None and s.observation.call_id == call_id), None
    )


def agent_messages(traj: Trajectory) -> list[Step]:
    return [s for s in traj.steps if s.kind == "message" and s.actor == "agent"]


def final_text(traj: Trajectory) -> str:
    return traj.final_output.message or ""


def jlist(items: Iterable[Any]) -> list[JsonValue]:
    """A list typed as ``list[JsonValue]`` (lists are invariant, so ``list[str]`` isn't one for mypy)."""
    return list(items)
