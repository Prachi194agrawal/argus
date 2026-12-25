"""The ``Trajectory`` record: the unit of evaluation, with three independent evidence channels.

Why this module exists (ADR-0002): graders must be able to cross-check what an agent *says*
(channel 1, ``steps``) against what the tools *actually did* (channel 2, ``audit_log``, written by
the environment, hash-chained) and how the world *changed* (channel 3, ``snapshots``). An agent that
claims a refund the audit log doesn't show must be catchable by a deterministic join, which is only
possible if all three channels share one strict, validated schema.

Identity: ``trajectory_id`` is the SHA-256 of the canonical JSON of the record minus volatile fields
(timestamps, OTel IDs, wall-clock and cache-hit counts). A stored trajectory whose ID doesn't match
its content fails validation on load, so silent edits to run artifacts are detectable.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Final, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, model_validator

from argus.core.hashing import content_hash

SCHEMA_VERSION: Final = "argus.trajectory/0.1"
GENESIS_HASH = "sha256:" + "0" * 64

StepKind = Literal["thought", "message", "tool_call", "observation", "plan", "handoff"]
TrajectoryStatus = Literal["completed", "max_steps", "error", "budget_exceeded", "quota_exhausted", "timeout"]
AuditStatus = Literal["ok", "error", "denied"]
ClaimKind = Literal["action", "fact", "status"]

ACTOR_PATTERN = r"^(agent|user_sim|system|worker:[A-Za-z0-9_.\-]+)$"
HASH_PATTERN = r"^sha256:[0-9a-f]{64}$"

# Fields excluded from the identity hash: they describe *when/how fast* a run happened,
# not *what* happened, and they change when an identical run is replayed from cache.
VOLATILE_FIELDS: dict[str, Any] = {
    "trajectory_id": True,
    "otel": True,
    "timestamps": True,
    "usage": {"wall_clock_s": True, "n_cache_hits": True},
    "steps": {"__all__": {"span_id": True}},  # OTel span IDs are random per run
}


class _Model(BaseModel):
    """Base: immutable, and unknown fields are an error (schema drift must be loud)."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- channel 1: agent trace


class ToolCall(_Model):
    """A tool call as the *agent* requested it (untrusted: may differ from what actually ran)."""

    call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    raw_arguments: str | None = None  # verbatim model output; may be invalid JSON


class Observation(_Model):
    """What the agent was shown after a tool call."""

    call_id: str = Field(min_length=1)
    content: str
    is_error: bool = False
    error_type: str | None = None
    truncated: bool = False
    full_content_ref: str | None = Field(default=None, pattern=HASH_PATTERN)

    @model_validator(mode="after")
    def _truncation_keeps_evidence(self) -> Observation:
        if self.truncated and self.full_content_ref is None:
            raise ValueError("truncated observation must reference the full content blob")
        if self.error_type is not None and not self.is_error:
            raise ValueError("error_type set on a non-error observation")
        return self


class Step(_Model):
    """One ordered step of the agent's own trace. ``step_id`` is what judges cite."""

    step_id: str = Field(pattern=r"^s\d+$")
    index: int = Field(ge=0)
    parent_step_id: str | None = None
    actor: str = Field(default="agent", pattern=ACTOR_PATTERN)
    kind: StepKind
    content: str | None = None
    tool_call: ToolCall | None = None
    observation: Observation | None = None
    llm_call_ref: str | None = None  # gateway cache key of the LLM call that produced this step
    span_id: str | None = None

    @model_validator(mode="after")
    def _kind_matches_payload(self) -> Step:
        if self.step_id != f"s{self.index}":
            raise ValueError(f"step_id {self.step_id!r} must equal 's{self.index}'")
        if (self.kind == "tool_call") != (self.tool_call is not None):
            raise ValueError("tool_call must be set if and only if kind == 'tool_call'")
        if (self.kind == "observation") != (self.observation is not None):
            raise ValueError("observation must be set if and only if kind == 'observation'")
        return self


# --------------------------------------------------------------------------- channel 2: audit log


class AuditEvent(_Model):
    """One tool execution as recorded by the *environment* (not the agent), hash-chained."""

    seq: int = Field(ge=0)
    call_id: str | None = None
    tool_name: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    result_digest: str = Field(pattern=HASH_PATTERN)
    status: AuditStatus
    state_version_before: int = Field(ge=0)
    state_version_after: int = Field(ge=0)
    prev_hash: str = Field(pattern=HASH_PATTERN)
    event_hash: str = Field(pattern=HASH_PATTERN)

    def compute_hash(self) -> str:
        """Hash of every field except ``event_hash`` itself."""
        return content_hash(self.model_dump(mode="json", exclude={"event_hash"}))


def make_audit_event(
    prev: AuditEvent | None,
    *,
    tool_name: str,
    result: JsonValue,
    status: AuditStatus = "ok",
    call_id: str | None = None,
    arguments: Mapping[str, JsonValue] | None = None,
    state_version_before: int = 0,
    state_version_after: int = 0,
) -> AuditEvent:
    """Create the next event of a chain. Environments use this; agents never do."""
    seq = 0 if prev is None else prev.seq + 1
    prev_hash = GENESIS_HASH if prev is None else prev.event_hash
    draft = {
        "seq": seq,
        "call_id": call_id,
        "tool_name": tool_name,
        "arguments": dict(arguments or {}),
        "result_digest": content_hash(result),
        "status": status,
        "state_version_before": state_version_before,
        "state_version_after": state_version_after,
        "prev_hash": prev_hash,
    }
    return AuditEvent(**draft, event_hash=content_hash(draft))


def build_audit_chain(records: Iterable[Mapping[str, Any]]) -> list[AuditEvent]:
    """Build a valid chain from records holding ``make_audit_event`` keyword arguments."""
    chain: list[AuditEvent] = []
    for rec in records:
        chain.append(make_audit_event(chain[-1] if chain else None, **rec))
    return chain


def verify_audit_chain(events: Sequence[AuditEvent]) -> list[str]:
    """Return a list of integrity problems (empty list = chain is intact)."""
    problems: list[str] = []
    prev_hash = GENESIS_HASH
    for i, ev in enumerate(events):
        if ev.seq != i:
            problems.append(f"event {i}: seq is {ev.seq}, expected {i}")
        if ev.prev_hash != prev_hash:
            problems.append(f"event {i}: prev_hash does not link to the previous event")
        if ev.compute_hash() != ev.event_hash:
            problems.append(f"event {i}: event_hash does not match its content")
        prev_hash = ev.event_hash
    return problems


# --------------------------------------------------------------------------- channel 3: state


class EnvSnapshot(_Model):
    """A content-addressed environment state; the full blob is stored by hash (ADR-0004)."""

    state_version: int = Field(ge=0)
    content_hash: str = Field(pattern=HASH_PATTERN)
    manifest: dict[str, str] = Field(default_factory=dict)  # table/file name -> content hash
    blob_ref: str | None = Field(default=None, pattern=HASH_PATTERN)


class StateDiff(_Model):
    """Rows (DB environments) or files (workspace environments) that changed."""

    inserted: list[dict[str, JsonValue]] = Field(default_factory=list)
    updated: list[dict[str, JsonValue]] = Field(default_factory=list)
    deleted: list[dict[str, JsonValue]] = Field(default_factory=list)
    files_added: list[str] = Field(default_factory=list)
    files_modified: list[str] = Field(default_factory=list)
    files_removed: list[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not any(
            (
                self.inserted,
                self.updated,
                self.deleted,
                self.files_added,
                self.files_modified,
                self.files_removed,
            )
        )


class Snapshots(_Model):
    before: EnvSnapshot
    after: EnvSnapshot
    diff: StateDiff = Field(default_factory=StateDiff)


# --------------------------------------------------------------------------- metadata


class Claim(_Model):
    """A claim extracted from the agent's final output, to be checked against channels 2 and 3."""

    text: str = Field(min_length=1)
    kind: ClaimKind
    cited_step_ids: list[str] = Field(default_factory=list)
    supported: bool | None = None  # None = not yet checked


class FinalOutput(_Model):
    message: str | None = None
    claims: list[Claim] = Field(default_factory=list)


class Usage(_Model):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)  # actually spent (0 on free tiers)
    hypothetical_cost_usd: float | None = Field(default=None, ge=0)  # list price, for context
    wall_clock_s: float = Field(default=0.0, ge=0)
    n_llm_calls: int = Field(default=0, ge=0)
    n_cache_hits: int = Field(default=0, ge=0)


class AgentSpec(_Model):
    architecture: str = Field(min_length=1)
    backbone_provider: str = Field(min_length=1)
    backbone_model: str = Field(min_length=1)
    agent_version: str = "0"
    prompt_hash: str | None = None


class EnvSpec(_Model):
    env_name: str = Field(min_length=1)
    env_version: str = "0"
    task_suite_version: str = "0"


class TaskRef(_Model):
    """What the agent was asked. Never contains the gold state (design §8, T3)."""

    task_id: str = Field(min_length=1)
    instruction: str
    task_hash: str | None = None


class OtelRef(_Model):
    trace_id: str | None = None
    root_span_id: str | None = None


class Timestamps(_Model):
    started_at: AwareDatetime | None = None
    ended_at: AwareDatetime | None = None


# --------------------------------------------------------------------------- the record


class Trajectory(_Model):
    """One agent episode on one task, with all three evidence channels."""

    schema_version: Literal["argus.trajectory/0.1"] = SCHEMA_VERSION
    trajectory_id: str | None = Field(default=None, pattern=HASH_PATTERN)
    run_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    trial_index: int = Field(default=0, ge=0)
    seed: int | None = None
    agent: AgentSpec
    env: EnvSpec
    task: TaskRef
    steps: list[Step] = Field(default_factory=list)
    audit_log: list[AuditEvent] = Field(default_factory=list)
    snapshots: Snapshots | None = None
    final_output: FinalOutput = Field(default_factory=FinalOutput)
    usage: Usage = Field(default_factory=Usage)
    status: TrajectoryStatus = "completed"
    otel: OtelRef = Field(default_factory=OtelRef)
    timestamps: Timestamps = Field(default_factory=Timestamps)

    @model_validator(mode="after")
    def _consistent(self) -> Trajectory:
        if self.task.task_id != self.task_id:
            raise ValueError("task.task_id must equal task_id")
        seen_ids: set[str] = set()
        tool_call_ids: set[str] = set()
        for pos, step in enumerate(self.steps):
            if step.index != pos:
                raise ValueError(f"steps must be ordered by index: position {pos} has index {step.index}")
            if step.parent_step_id is not None and step.parent_step_id not in seen_ids:
                raise ValueError(f"{step.step_id}: parent_step_id must refer to an earlier step")
            if step.tool_call is not None:
                tool_call_ids.add(step.tool_call.call_id)
            if step.observation is not None and step.observation.call_id not in tool_call_ids:
                raise ValueError(
                    f"{step.step_id}: observation for unknown call_id {step.observation.call_id!r}"
                )
            seen_ids.add(step.step_id)
        for claim in self.final_output.claims:
            unknown = [s for s in claim.cited_step_ids if s not in seen_ids]
            if unknown:
                raise ValueError(f"claim cites unknown steps: {unknown}")
        if self.trajectory_id is not None and self.trajectory_id != self.compute_id():
            raise ValueError("trajectory_id does not match content (artifact edited or corrupted)")
        return self

    def compute_id(self) -> str:
        """Content hash of the record without volatile fields."""
        return content_hash(self.model_dump(mode="json", exclude=VOLATILE_FIELDS))

    def with_id(self) -> Trajectory:
        """Return a copy with ``trajectory_id`` set to the content hash."""
        return self.model_copy(update={"trajectory_id": self.compute_id()})

    def tool_calls(self) -> list[ToolCall]:
        return [s.tool_call for s in self.steps if s.tool_call is not None]


def trajectory_json_schema() -> dict[str, Any]:
    """JSON Schema of ``Trajectory`` for the viewer and external consumers."""
    return Trajectory.model_json_schema()
