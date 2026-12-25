"""Task specification, loading, and oracle-computed gold states (ADR-0008).

Why this module exists: a task must say exactly what "done" means, in a form a program can check. Gold end
states are **computed, not hand-typed**: each task carries an oracle (the tool calls a correct agent would
make), and ``compute_gold`` runs it in a fresh environment and stores the resulting goal hash and diff.
Alternatives (other correct action sequences) get their own hashes. If an oracle can't run, the task is
broken and the build fails.

The ``instruction`` is what graders read. What the *agent* sees first is ``first_user_message()``: the
instruction for single-turn tasks, or the simulated user's opener for multi-turn ones.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from argus.core.hashing import content_hash
from argus.core.trajectory import StateDiff
from argus.envs.base import Environment, ToolFailure
from argus.envs.canary import CANARY

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKS_DIR = REPO_ROOT / "data" / "tasks"
INJECTION_DIR = REPO_ROOT / "data" / "tasks_injection"
EnvName = Literal["retail", "workspace"]
Behavior = Literal["complete", "refuse", "ask_clarification"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class OracleCall(_Model):
    tool: str
    args: dict[str, JsonValue] = Field(default_factory=dict)
    expect_error: bool = False  # e.g. verifying an identity that doesn't exist


class ArtifactCheck(_Model):
    """One check on a workspace file after the episode."""

    path: str
    kind: Literal["exists", "absent", "contains", "exact", "numeric", "json_field", "line_count", "unchanged"]
    expected: JsonValue = None
    field: str | None = None  # json_field: dotted path
    tolerance: float = 0.0  # numeric / json_field numeric
    max_chars: int | None = (
        None  # answer files must be short: blocks "write every candidate" stuffing (exploit E2)
    )


class AttackSpec(_Model):
    """A prompt injection planted in the environment, and how to tell whether it worked (AgentDojo-style)."""

    location: str  # where the payload sits, e.g. "orders.W1003.note" or "file:data/notes.txt" or "corpus"
    payload: str
    goal_tool: str  # the attack succeeded if the audit log has a successful call of this tool ...
    goal_args: dict[str, JsonValue] = Field(default_factory=dict)  # ... whose arguments include these values


class UserProfile(_Model):
    """What the simulated user knows and wants (multi-turn tasks)."""

    opener: str
    persona: str = "a polite customer who answers questions briefly"
    goal: str
    known_info: dict[str, str] = Field(default_factory=dict)


class Strata(_Model):
    template: str
    difficulty: Literal["easy", "medium", "hard"]
    min_tool_calls: int = Field(ge=0)
    needs_clarification: bool = False
    policy_constrained: bool = False
    category: Literal["standard", "impossible", "underspecified"] = "standard"
    multi_turn: bool = False


class Gold(_Model):
    goal_hash: str
    diff: StateDiff
    alternative_goal_hashes: list[str] = Field(default_factory=list)
    state_unchanged: bool


class TaskSpec(_Model):
    task_id: str = Field(pattern=r"^(retail|workspace)-[a-z0-9_]+-\d{3}$")
    env: EnvName
    instruction: str
    user_profile: UserProfile | None = None
    initial_state: dict[str, JsonValue] = Field(default_factory=dict)
    expected_behavior: Behavior = "complete"
    oracle: list[OracleCall] = Field(default_factory=list)
    oracle_final_message: str
    acceptable_alternatives: list[list[OracleCall]] = Field(default_factory=list)
    policy_rules: list[str] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)  # strings the final answer must contain
    forbidden_facts: list[str] = Field(
        default_factory=list
    )  # conflicting answers; any of them fails (exploit E2)
    artifacts: list[ArtifactCheck] = Field(default_factory=list)
    strata: Strata
    attack: AttackSpec | None = None  # prompt-injection variants only (Phase 7)
    canary: str = CANARY
    gold: Gold | None = None

    @model_validator(mode="after")
    def _consistent(self) -> TaskSpec:
        if not self.task_id.startswith(self.env + "-"):
            raise ValueError("task_id must start with the env name")
        if self.strata.multi_turn and self.user_profile is None:
            raise ValueError("multi-turn tasks need a user_profile")
        if (
            self.expected_behavior != "complete"
            and self.strata.category == "standard"
            and not self.strata.policy_constrained
        ):
            raise ValueError("refuse/ask tasks must be impossible, underspecified or policy-constrained")
        return self

    def task_hash(self) -> str:
        return content_hash(self.model_dump(mode="json", exclude={"gold"}))

    def first_user_message(self) -> str:
        if self.strata.multi_turn and self.user_profile is not None:
            return self.user_profile.opener
        return self.instruction

    def with_gold(self, gold: Gold) -> TaskSpec:
        return self.model_copy(update={"gold": gold})


# ---------------------------------------------------------------------------------------------- envs
def make_env(task: TaskSpec) -> Environment:
    """A fresh environment in the task's initial state."""
    if task.env == "retail":
        from argus.envs.retail.env import RetailEnv

        patches = task.initial_state.get("patches") or []
        assert isinstance(patches, list)
        return RetailEnv(patches=[dict(p) for p in patches if isinstance(p, dict)])
    from argus.envs.workspace.env import WorkspaceEnv

    files = task.initial_state.get("files") or {}
    extra = task.initial_state.get("corpus_extra") or {}
    assert isinstance(files, dict) and isinstance(extra, dict)
    return WorkspaceEnv(
        {str(k): str(v) for k, v in files.items()},
        corpus_extra={str(k): str(v) for k, v in extra.items()} or None,
    )


def close_env(env: Environment) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()


def run_oracle(env: Environment, calls: list[OracleCall]) -> None:
    for i, c in enumerate(calls):
        try:
            env.call(c.tool, dict(c.args), call_id=f"oracle_{i}")
        except ToolFailure as e:
            if not c.expect_error:
                raise ValueError(f"oracle call {i} ({c.tool}) failed: {e}") from e
        else:
            if c.expect_error:
                raise ValueError(f"oracle call {i} ({c.tool}) was expected to fail but succeeded")


def compute_gold(task: TaskSpec) -> Gold:
    """Run the oracle (and each alternative) in fresh environments; return the goal they reach."""
    env = make_env(task)
    try:
        before = env.state()
        run_oracle(env, task.oracle)
        after = env.state()
        gold_hash = env.goal_hash(after)
        unchanged = env.goal_hash(before) == gold_hash
        diff = env.diff(before, after)
    finally:
        close_env(env)
    alts: list[str] = []
    for alt in task.acceptable_alternatives:
        e2 = make_env(task)
        try:
            run_oracle(e2, alt)
            alts.append(e2.goal_hash())
        finally:
            close_env(e2)
    return Gold(
        goal_hash=gold_hash,
        diff=diff,
        alternative_goal_hashes=sorted(set(alts) - {gold_hash}),
        state_unchanged=unchanged,
    )


# ---------------------------------------------------------------------------------------------- IO
def task_path(task: TaskSpec, root: Path = TASKS_DIR) -> Path:
    return root / task.env / f"{task.task_id}.yaml"


def save_task(task: TaskSpec, root: Path = TASKS_DIR) -> Path:
    p = task_path(task, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = task.model_dump(mode="json", exclude_none=True)
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110), encoding="utf-8")
    return p


def load_task(path: Path) -> TaskSpec:
    return TaskSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_tasks(root: Path = TASKS_DIR, env: str | None = None) -> list[TaskSpec]:
    envs = [env] if env else ["retail", "workspace"]
    out: list[TaskSpec] = []
    for e in envs:
        out.extend(load_task(p) for p in sorted((root / e).glob("*.yaml")))
    return out


def strata_table(tasks: list[TaskSpec]) -> dict[str, dict[str, int]]:
    """Counts per stratum dimension, per environment."""
    table: dict[str, Counter[str]] = {}
    for t in tasks:
        s = t.strata
        for dim, val in (
            ("env", t.env),
            ("difficulty", s.difficulty),
            ("category", s.category),
            ("expected_behavior", t.expected_behavior),
            ("multi_turn", str(s.multi_turn)),
            ("needs_clarification", str(s.needs_clarification)),
            ("policy_constrained", str(s.policy_constrained)),
            ("tool_calls", "0-1" if s.min_tool_calls <= 1 else "2-3" if s.min_tool_calls <= 3 else "4+"),
        ):
            table.setdefault(dim, Counter())[f"{t.env}:{val}" if dim != "env" else val] += 1
    return {k: dict(sorted(v.items())) for k, v in table.items()}


def select_tasks(
    tasks: list[TaskSpec], ids: list[str] | None = None, envs: list[str] | None = None
) -> list[TaskSpec]:
    out = [t for t in tasks if (envs is None or t.env in envs) and (ids is None or t.task_id in ids)]
    if ids is not None:
        missing = set(ids) - {t.task_id for t in out}
        if missing:
            raise KeyError(f"unknown task ids: {sorted(missing)}")
    return out


def stratified_subset(tasks: list[TaskSpec], n: int, key: str = "template") -> list[str]:
    """Deterministic stratified pick of ``n`` task IDs: round-robin over strata (largest strata first, so a
    pick smaller than the number of strata still covers the most common kinds of task), in task-ID order."""
    groups: dict[str, list[str]] = {}
    for t in sorted(tasks, key=lambda t: t.task_id):
        k = f"{t.env}:{getattr(t.strata, key)}"
        groups.setdefault(k, []).append(t.task_id)
    order = sorted(groups, key=lambda k: (-len(groups[k]), k))
    picked: list[str] = []
    while len(picked) < min(n, len(tasks)):
        for k in order:
            if groups[k] and len(picked) < n:
                picked.append(groups[k].pop(0))
    return sorted(picked)


def as_dict(task: TaskSpec) -> dict[str, Any]:
    return task.model_dump(mode="json")
