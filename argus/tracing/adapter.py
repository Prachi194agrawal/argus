"""Adapter: OTel ``gen_ai.*`` spans -> Argus ``Trajectory`` (channel 1, the agent's own trace).

Why this module exists (ADR-0002): telemetry and evaluation use different shapes. Spans are the
standard *telemetry* format (viewable in Jaeger); ``Trajectory`` is the *evaluation* unit. This
module is the only place that knows how one maps to the other, so a semconv change after v0.1.0
touches this file and ``semconv.py`` only.

Mapping:
- ``chat {model}`` span output messages -> ``tool_call`` steps (one per tool_call part) and a
  ``thought`` (text next to tool calls, or a reasoning part) or ``message`` (text alone) step.
- ``execute_tool {name}`` span -> ``observation`` step (result or error). If no inference span
  announced that ``call_id`` (e.g. content capture off), a ``tool_call`` step is synthesised from the
  span's own arguments so every observation still has its call.
- ``argus.step`` span events -> steps of the given kind (``plan``, ``handoff``, ...).
- Actor: the span's own ``argus.actor`` attribute, else the nearest enclosing agent span: the root
  agent is ``agent``, nested agents are ``worker:<agent name>``.

Channels 2 (audit log) and 3 (snapshots) are *not* derived from spans: they come from the
environment and are passed in, because the agent's telemetry must never be their source.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from argus.core.trajectory import (
    AgentSpec,
    AuditEvent,
    EnvSpec,
    FinalOutput,
    Observation,
    OtelRef,
    Snapshots,
    Step,
    StepKind,
    TaskRef,
    Timestamps,
    ToolCall,
    Trajectory,
    TrajectoryStatus,
    Usage,
)
from argus.tracing import semconv as sc
from argus.tracing.jsonl import SpanRecord

_STEP_KINDS: set[str] = {"thought", "message", "tool_call", "observation", "plan", "handoff"}
_TEXT_KINDS: set[str] = {"thought", "message", "plan", "handoff"}


class AdapterError(ValueError):
    """Spans can't be turned into a trajectory (e.g. no root agent span)."""


def _op(span: SpanRecord) -> str | None:
    v = span.attr(sc.GEN_AI_OPERATION_NAME)
    return str(v) if v is not None else None


def _loads(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def find_root(spans: Sequence[SpanRecord]) -> SpanRecord:
    ids = {s.span_id for s in spans}
    roots = [
        s
        for s in spans
        if _op(s) in sc.AGENT_OPERATIONS and (s.parent_span_id is None or s.parent_span_id not in ids)
    ]
    if len(roots) != 1:
        raise AdapterError(f"expected exactly one root agent span, found {len(roots)}")
    return roots[0]


class _Item:
    """A step before indices are assigned."""

    __slots__ = (
        "actor",
        "content",
        "kind",
        "llm_ref",
        "observation",
        "order",
        "span_id",
        "time",
        "tool_call",
    )

    def __init__(
        self,
        *,
        kind: StepKind,
        time: int,
        order: int,
        actor: str,
        span_id: str,
        content: str | None = None,
        tool_call: ToolCall | None = None,
        observation: Observation | None = None,
        llm_ref: str | None = None,
    ) -> None:
        self.kind = kind
        self.time = time
        self.order = order
        self.actor = actor
        self.span_id = span_id
        self.content = content
        self.tool_call = tool_call
        self.observation = observation
        self.llm_ref = llm_ref


def spans_to_steps(spans: Sequence[SpanRecord]) -> list[Step]:
    """Build the ordered step list for the single agent trace contained in ``spans``."""
    root = find_root(spans)
    trace_spans = [s for s in spans if s.trace_id == root.trace_id]
    by_id = {s.span_id: s for s in trace_spans}

    def actor_of(span: SpanRecord) -> str:
        own = span.attr(sc.ARGUS_ACTOR)
        if own:
            return str(own)
        cur: SpanRecord | None = span
        while cur is not None:
            if _op(cur) in sc.AGENT_OPERATIONS:
                if cur.attr(sc.ARGUS_ACTOR):
                    return str(cur.attr(sc.ARGUS_ACTOR))
                if cur.span_id == root.span_id:
                    return "agent"
                return f"worker:{cur.attr(sc.GEN_AI_AGENT_NAME) or 'unnamed'}"
            cur = by_id.get(cur.parent_span_id) if cur.parent_span_id else None
        return "agent"

    items: list[_Item] = []
    order = 0
    announced_calls: set[str] = set()

    # Pass 1: inference outputs (what the agent decided to do).
    for span in sorted(trace_spans, key=lambda s: (s.start_time_unix_nano, s.span_id)):
        if _op(span) != sc.OP_CHAT:
            continue
        outputs = _loads(span.attr(sc.GEN_AI_OUTPUT_MESSAGES))
        if not isinstance(outputs, list) or not outputs:
            continue
        msg = outputs[0]  # choice 0 is the one the agent acted on
        parts = msg.get("parts", []) if isinstance(msg, dict) else []
        has_calls = any(p.get("type") == sc.PART_TOOL_CALL for p in parts)
        hinted = span.attr(sc.ARGUS_STEP_KIND)  # e.g. planner output is a "plan", not a "message"
        text_kind: StepKind = "thought" if has_calls else "message"
        if isinstance(hinted, str) and hinted in _TEXT_KINDS:
            text_kind = hinted  # type: ignore[assignment]
        actor = actor_of(span)
        ref = span.attr(sc.ARGUS_REQUEST_KEY)
        for p in parts:
            ptype = p.get("type")
            order += 1
            common: dict[str, Any] = {
                "time": span.end_time_unix_nano,
                "order": order,
                "actor": actor,
                "span_id": span.span_id,
                "llm_ref": ref,
            }
            if ptype == sc.PART_TEXT and p.get("content"):
                items.append(_Item(kind=text_kind, content=str(p["content"]), **common))
            elif ptype == sc.PART_REASONING and p.get("content"):
                items.append(_Item(kind="thought", content=str(p["content"]), **common))
            elif ptype == sc.PART_TOOL_CALL:
                call_id = str(p.get("id") or "")
                args = p.get("arguments")
                tc = ToolCall(
                    call_id=call_id,
                    tool_name=str(p.get("name") or ""),
                    arguments=args if isinstance(args, dict) else {},
                    raw_arguments=None if isinstance(args, dict) else (None if args is None else str(args)),
                )
                announced_calls.add(call_id)
                items.append(_Item(kind="tool_call", tool_call=tc, **common))

    # Pass 2: tool executions (what the agent was shown) and explicit step events.
    for span in sorted(trace_spans, key=lambda s: (s.start_time_unix_nano, s.span_id)):
        actor = actor_of(span)
        if _op(span) == sc.OP_EXECUTE_TOOL:
            call_id = str(span.attr(sc.GEN_AI_TOOL_CALL_ID) or span.span_id)
            if call_id not in announced_calls:
                args = _loads(span.attr(sc.GEN_AI_TOOL_CALL_ARGUMENTS, "{}"))
                order += 1
                items.append(
                    _Item(
                        kind="tool_call",
                        time=span.start_time_unix_nano,
                        order=order,
                        actor=actor,
                        span_id=span.span_id,
                        tool_call=ToolCall(
                            call_id=call_id,
                            tool_name=str(span.attr(sc.GEN_AI_TOOL_NAME) or ""),
                            arguments=args if isinstance(args, dict) else {},
                        ),
                    )
                )
                announced_calls.add(call_id)
            is_error = bool(span.attr(sc.ARGUS_TOOL_IS_ERROR, span.status_code == "ERROR"))
            if is_error:
                content = str(span.attr(sc.ARGUS_TOOL_ERROR_MESSAGE) or span.status_description or "")
                error_type = str(span.attr(sc.ERROR_TYPE) or "tool_error")
            else:
                raw = span.attr(sc.GEN_AI_TOOL_CALL_RESULT, "")
                content, error_type = (raw if isinstance(raw, str) else json.dumps(raw)), None
            order += 1
            items.append(
                _Item(
                    kind="observation",
                    time=span.end_time_unix_nano,
                    order=order,
                    actor=actor,
                    span_id=span.span_id,
                    observation=Observation(
                        call_id=call_id, content=content, is_error=is_error, error_type=error_type
                    ),
                )
            )
        for ev in span.events:
            if ev.name != sc.ARGUS_STEP_EVENT:
                continue
            kind = str(ev.attributes.get(sc.ARGUS_STEP_KIND, ""))
            if kind not in _STEP_KINDS or kind in ("tool_call", "observation"):
                raise AdapterError(f"invalid argus.step kind {kind!r}")
            order += 1
            items.append(
                _Item(
                    kind=kind,  # type: ignore[arg-type]
                    time=ev.time_unix_nano,
                    order=order,
                    span_id=span.span_id,
                    actor=str(ev.attributes.get(sc.ARGUS_ACTOR) or actor),
                    content=str(ev.attributes.get(sc.ARGUS_STEP_CONTENT, "")),
                )
            )

    items.sort(key=lambda it: (it.time, it.order))
    return [
        Step(
            step_id=f"s{i}",
            index=i,
            actor=it.actor,
            kind=it.kind,
            content=it.content,
            tool_call=it.tool_call,
            observation=it.observation,
            llm_call_ref=it.llm_ref,
            span_id=it.span_id,
        )
        for i, it in enumerate(items)
    ]


def usage_from_spans(spans: Sequence[SpanRecord]) -> Usage:
    root = find_root(spans)
    chats = [s for s in spans if s.trace_id == root.trace_id and _op(s) == sc.OP_CHAT]
    hypo = [
        float(s.attr(sc.ARGUS_HYPOTHETICAL_COST_USD))
        for s in chats
        if s.attr(sc.ARGUS_HYPOTHETICAL_COST_USD) is not None
    ]
    return Usage(
        input_tokens=sum(int(s.attr(sc.GEN_AI_USAGE_INPUT_TOKENS, 0)) for s in chats),
        output_tokens=sum(int(s.attr(sc.GEN_AI_USAGE_OUTPUT_TOKENS, 0)) for s in chats),
        cost_usd=sum(float(s.attr(sc.ARGUS_COST_USD, 0.0)) for s in chats),
        hypothetical_cost_usd=sum(hypo) if hypo else None,
        wall_clock_s=max(0.0, (root.end_time_unix_nano - root.start_time_unix_nano) / 1e9),
        n_llm_calls=len(chats),
        n_cache_hits=sum(1 for s in chats if s.attr(sc.ARGUS_CACHE_HIT)),
    )


def _dt(ns: int) -> datetime:
    return datetime.fromtimestamp(ns / 1e9, UTC)


def spans_to_trajectory(
    spans: Sequence[SpanRecord],
    *,
    run_id: str,
    task: TaskRef,
    agent: AgentSpec,
    env: EnvSpec,
    trial_index: int = 0,
    seed: int | None = None,
    audit_log: Sequence[AuditEvent] = (),
    snapshots: Snapshots | None = None,
    final_output: FinalOutput | None = None,
    status: TrajectoryStatus = "completed",
) -> Trajectory:
    """Assemble a full ``Trajectory``. Channels 2 and 3 come from the environment, not from spans."""
    root = find_root(spans)
    steps = spans_to_steps(spans)
    if final_output is None:
        last_msg = next(
            (s.content for s in reversed(steps) if s.kind == "message" and s.actor == "agent"), None
        )
        final_output = FinalOutput(message=last_msg)
    traj = Trajectory(
        run_id=run_id,
        task_id=task.task_id,
        trial_index=trial_index,
        seed=seed,
        agent=agent,
        env=env,
        task=task,
        steps=steps,
        audit_log=list(audit_log),
        snapshots=snapshots,
        final_output=final_output,
        usage=usage_from_spans(spans),
        status=status,
        otel=OtelRef(trace_id=root.trace_id, root_span_id=root.span_id),
        timestamps=Timestamps(
            started_at=_dt(root.start_time_unix_nano), ended_at=_dt(root.end_time_unix_nano)
        ),
    )
    return traj.with_id()
