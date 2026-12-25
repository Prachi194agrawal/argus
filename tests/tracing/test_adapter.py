"""Spans -> Trajectory adapter, JSONL exporter round-trip, and message conversion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from argus.core.trajectory import AgentSpec, EnvSpec, TaskRef
from argus.gateway.backends import FakeBackend, text_completion
from argus.tracing.adapter import AdapterError, spans_to_steps, spans_to_trajectory, usage_from_spans
from argus.tracing.instrument import AgentTracer
from argus.tracing.jsonl import SpanRecord, read_spans, span_to_record
from argus.tracing.messages import to_semconv_input, to_semconv_output
from argus.tracing.setup import TracingHandle, configure_tracing
from tests.conftest import GatewayFactory, req

TC = {"id": "c1", "type": "function", "function": {"name": "get_order", "arguments": '{"order_id": "1"}'}}


def records(handle: TracingHandle) -> list[SpanRecord]:
    assert handle.memory is not None
    return [span_to_record(s) for s in handle.memory.get_finished_spans()]


async def run_episode(
    make_gateway: GatewayFactory, handle: TracingHandle, *, capture: bool = True, tool_fails: bool = False
) -> None:
    backend = FakeBackend(script=[text_completion("checking", tool_calls=[TC]), text_completion("All done.")])
    gw = make_gateway(backend, tracer=handle.tracer, capture_content=capture)
    at = AgentTracer(handle.tracer, capture_content=capture)
    with at.invoke_agent("react", provider="fake", model="m", run_id="r", task_id="t"):
        at.step("plan", "1) look up 2) answer")
        await gw.complete(req(content="q1"))
        try:
            with at.execute_tool("get_order", "c1", {"order_id": "1"}) as ts:
                if tool_fails:
                    raise TimeoutError("tool timed out")
                ts.set_result({"status": "delivered"})
        except TimeoutError:
            pass
        await gw.complete(req(content="q2"))


async def test_steps_from_spans(make_gateway: GatewayFactory) -> None:
    handle = configure_tracing(in_memory=True)
    await run_episode(make_gateway, handle)
    steps = spans_to_steps(records(handle))
    assert [s.kind for s in steps] == ["plan", "thought", "tool_call", "observation", "message"]
    tc, obs = steps[2].tool_call, steps[3].observation
    assert tc is not None and tc.call_id == "c1" and tc.arguments == {"order_id": "1"}
    assert obs is not None and json.loads(obs.content) == {"status": "delivered"} and not obs.is_error
    assert steps[1].llm_call_ref is not None and steps[1].llm_call_ref.startswith("sha256:")
    assert all(s.actor == "agent" for s in steps)


async def test_tool_error_and_content_capture_off(make_gateway: GatewayFactory) -> None:
    handle = configure_tracing(in_memory=True)
    await run_episode(make_gateway, handle, capture=False, tool_fails=True)
    steps = spans_to_steps(records(handle))
    # No output messages captured -> the tool_call step is synthesised from the tool span.
    assert [s.kind for s in steps] == ["plan", "tool_call", "observation"]
    obs = steps[2].observation
    assert obs is not None and obs.is_error and obs.error_type == "TimeoutError"


async def test_full_trajectory_and_usage(make_gateway: GatewayFactory) -> None:
    handle = configure_tracing(in_memory=True)
    await run_episode(make_gateway, handle)
    spans = records(handle)
    traj = spans_to_trajectory(
        spans,
        run_id="r",
        task=TaskRef(task_id="t", instruction="x"),
        agent=AgentSpec(architecture="react", backbone_provider="fake", backbone_model="m"),
        env=EnvSpec(env_name="toy"),
    )
    assert traj.trajectory_id == traj.compute_id()
    assert traj.final_output.message == "All done."
    assert traj.usage.n_llm_calls == 2 and traj.usage.input_tokens == 20
    assert traj.otel.trace_id is not None and traj.timestamps.started_at is not None
    assert usage_from_spans(spans).cost_usd == 0.0


async def test_nested_worker_and_user_sim_actors(make_gateway: GatewayFactory) -> None:
    handle = configure_tracing(in_memory=True)
    at = AgentTracer(handle.tracer)
    with at.invoke_agent("supervisor", provider="fake", model="m", workflow=True):
        at.step("handoff", "delegate to researcher")
        with (
            at.invoke_agent("researcher", provider="fake", model="m"),
            at.execute_tool("search", "c9", {"q": "x"}) as ts,
        ):
            ts.set_result("found")
        at.step("message", "Hi, can you confirm?", actor="user_sim")
    steps = spans_to_steps(records(handle))
    assert [(s.kind, s.actor) for s in steps] == [
        ("handoff", "agent"),
        ("tool_call", "worker:researcher"),
        ("observation", "worker:researcher"),
        ("message", "user_sim"),
    ]


def test_adapter_errors() -> None:
    handle = configure_tracing(in_memory=True)
    with handle.tracer.start_as_current_span("not an agent"):
        pass
    with pytest.raises(AdapterError, match="root agent span"):
        spans_to_steps(records(handle))
    handle2 = configure_tracing(in_memory=True)
    at = AgentTracer(handle2.tracer)
    with at.invoke_agent("a", provider="fake", model="m"):
        at.step("observation", "not allowed as an event")
    with pytest.raises(AdapterError, match=r"invalid argus\.step"):
        spans_to_steps(records(handle2))


async def test_jsonl_round_trip(tmp_path: Path, make_gateway: GatewayFactory) -> None:
    path = tmp_path / "traces.jsonl"
    handle = configure_tracing(jsonl_path=path, in_memory=True)
    await run_episode(make_gateway, handle)
    handle.shutdown()
    from_file = read_spans(path)
    assert sorted(r.span_id for r in from_file) == sorted(r.span_id for r in records(handle))
    assert [s.kind for s in spans_to_steps(from_file)] == [s.kind for s in spans_to_steps(records(handle))]


def test_otlp_exporter_can_be_configured() -> None:
    handle = configure_tracing(otlp_endpoint="http://127.0.0.1:9/v1/traces")
    handle.shutdown()  # no spans emitted -> nothing to send


def test_message_conversion() -> None:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "be nice"},
        {"role": "user", "content": [{"type": "text", "text": "hello"}, {"type": "image_url"}]},
        {"role": "assistant", "content": None, "tool_calls": [TC]},
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
    ]
    out = to_semconv_input(msgs)
    assert out[0]["parts"] == [{"type": "text", "content": "be nice"}]
    assert out[1]["parts"] == [{"type": "text", "content": "hello"}]
    assert out[2]["parts"][0]["arguments"] == {"order_id": "1"}
    assert out[3]["parts"][0] == {"type": "tool_call_response", "id": "c1", "response": "{}"}
    bad_args = to_semconv_output(
        None, [{"id": "x", "function": {"name": "f", "arguments": "{not json"}}], None
    )
    assert bad_args["parts"][0]["arguments"] == "{not json" and "finish_reason" not in bad_args
