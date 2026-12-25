"""Instrumentation helpers that emit ``gen_ai.*`` spans for agents and tools.

Why this module exists: agents under test (Phase 2) must produce spans in exactly the shape the
adapter expects, following GenAI semconv v0.1.0: ``invoke_agent {name}`` / ``invoke_workflow {name}``
(in-process -> span kind INTERNAL) and ``execute_tool {tool}`` (INTERNAL). Inference spans
(``chat {model}``) come from the gateway. Steps that are neither (plans, handoffs) are recorded as
``argus.step`` span events.

Content capture (messages, tool arguments/results) is *Opt-In* in the spec. Argus turns it on by
default because all environments are synthetic (design §2) and the adapter needs the content.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, Tracer

from argus.tracing import semconv as sc


def _json(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True)


class ToolSpan:
    """Handle for an open ``execute_tool`` span."""

    def __init__(self, span: Span, capture_content: bool) -> None:
        self.span = span
        self._capture = capture_content
        self.result_set = False

    def set_result(self, result: Any) -> None:
        if self._capture:
            self.span.set_attribute(sc.GEN_AI_TOOL_CALL_RESULT, _json(result))
        self.span.set_attribute(sc.ARGUS_TOOL_IS_ERROR, False)
        self.result_set = True

    def set_error(self, message: str, error_type: str = "tool_error") -> None:
        self.span.set_attribute(sc.ARGUS_TOOL_IS_ERROR, True)
        self.span.set_attribute(sc.ERROR_TYPE, error_type)
        if self._capture:
            self.span.set_attribute(sc.ARGUS_TOOL_ERROR_MESSAGE, message)
        self.span.set_status(Status(StatusCode.ERROR, message[:200]))
        self.result_set = True


class AgentTracer:
    def __init__(self, tracer: Tracer | None = None, *, capture_content: bool = True) -> None:
        self.tracer = tracer or trace.get_tracer("argus.agents")
        self.capture_content = capture_content

    @contextmanager
    def invoke_agent(
        self,
        agent_name: str,
        *,
        provider: str,
        model: str,
        workflow: bool = False,
        actor: str | None = None,
        agent_id: str | None = None,
        agent_version: str | None = None,
        conversation_id: str | None = None,
        run_id: str | None = None,
        task_id: str | None = None,
    ) -> Iterator[Span]:
        """Span for one agent (or workflow) invocation. Nest it for supervisor -> worker calls."""
        op = sc.OP_INVOKE_WORKFLOW if workflow else sc.OP_INVOKE_AGENT
        attrs: dict[str, Any] = {
            sc.GEN_AI_OPERATION_NAME: op,
            sc.GEN_AI_AGENT_NAME: agent_name,
            sc.GEN_AI_PROVIDER_NAME: sc.provider_name(provider),
            sc.GEN_AI_REQUEST_MODEL: model,
        }
        optional = {
            sc.ARGUS_ACTOR: actor,
            sc.GEN_AI_AGENT_ID: agent_id,
            sc.GEN_AI_AGENT_VERSION: agent_version,
            sc.GEN_AI_CONVERSATION_ID: conversation_id,
            sc.ARGUS_RUN_ID: run_id,
            sc.ARGUS_TASK_ID: task_id,
        }
        attrs.update({k: v for k, v in optional.items() if v is not None})
        with self.tracer.start_as_current_span(
            f"{op} {agent_name}", kind=SpanKind.INTERNAL, attributes=attrs
        ) as s:
            yield s

    @contextmanager
    def execute_tool(
        self,
        tool_name: str,
        call_id: str,
        arguments: Mapping[str, Any],
        *,
        tool_type: str = "function",
        actor: str | None = None,
    ) -> Iterator[ToolSpan]:
        attrs: dict[str, Any] = {
            sc.GEN_AI_OPERATION_NAME: sc.OP_EXECUTE_TOOL,
            sc.GEN_AI_TOOL_NAME: tool_name,
            sc.GEN_AI_TOOL_CALL_ID: call_id,
            sc.GEN_AI_TOOL_TYPE: tool_type,
        }
        if self.capture_content:
            attrs[sc.GEN_AI_TOOL_CALL_ARGUMENTS] = _json(dict(arguments))
        if actor is not None:
            attrs[sc.ARGUS_ACTOR] = actor
        with self.tracer.start_as_current_span(
            f"{sc.OP_EXECUTE_TOOL} {tool_name}",
            kind=SpanKind.INTERNAL,
            attributes=attrs,
        ) as span:
            handle = ToolSpan(span, self.capture_content)
            try:
                yield handle
            except Exception as e:
                if not handle.result_set:
                    handle.set_error(str(e), type(e).__name__)
                raise

    def step(self, kind: str, content: str, *, actor: str | None = None) -> None:
        """Record a non-LLM, non-tool step (e.g. ``plan``, ``handoff``) on the current span."""
        attrs: dict[str, Any] = {sc.ARGUS_STEP_KIND: kind, sc.ARGUS_STEP_CONTENT: content}
        if actor is not None:
            attrs[sc.ARGUS_ACTOR] = actor
        trace.get_current_span().add_event(sc.ARGUS_STEP_EVENT, attributes=attrs)
