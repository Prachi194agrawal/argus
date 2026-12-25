"""Offline end-to-end demo: one scripted agent episode -> spans (Jaeger + JSONL) -> Trajectory -> replay.

Why this module exists: the Phase 1 gate asks for a demo trace viewable in Jaeger and as JSONL. With
a $0 budget and no keys required, the demo uses a *scripted* fake model behind the real ``Gateway``
(so cache, ledger, rate limiter and inference spans are all exercised) and a tiny in-memory retail
environment that writes its own hash-chained audit log and before/after snapshots. Nothing here is a
system under test; real environments and agents arrive in Phase 2.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import JsonValue

from argus.core.config import ModelRef, Preregistration, RunConfig
from argus.core.hashing import content_hash
from argus.core.store import RunStore
from argus.core.trajectory import (
    AgentSpec,
    AuditEvent,
    EnvSnapshot,
    EnvSpec,
    Snapshots,
    StateDiff,
    TaskRef,
    make_audit_event,
)
from argus.evaluators.builtin import BUILTIN_EVALUATORS
from argus.evaluators.replay import ReplayReport, replay
from argus.gateway.backends import FakeBackend, text_completion
from argus.gateway.cache import ResponseCache
from argus.gateway.capabilities import CapabilityRegistry
from argus.gateway.client import Gateway
from argus.gateway.ledger import Ledger
from argus.gateway.providers import ModelEntry, ProviderEntry, ProvidersConfig
from argus.gateway.ratelimit import RateLimiter
from argus.gateway.types import LLMRequest, RawCompletion
from argus.tracing.adapter import spans_to_trajectory
from argus.tracing.instrument import AgentTracer
from argus.tracing.jsonl import read_spans
from argus.tracing.setup import configure_tracing

DEMO_MODEL = "scripted-agent"
TASK = TaskRef(
    task_id="demo-refund-1001",
    instruction="Customer asks for a refund of order 1001 (delivered, $42.00). Policy allows it.",
)


class ToyRetailEnv:
    """Minimal stateful environment. It, not the agent, writes the audit log (channel 2)."""

    def __init__(self) -> None:
        self.state: dict[str, Any] = {
            "orders": {"1001": {"status": "delivered", "amount": 42.0, "refunded": False}}
        }
        self.version = 0
        self.audit: list[AuditEvent] = []

    def snapshot(self) -> EnvSnapshot:
        return EnvSnapshot(
            state_version=self.version,
            content_hash=content_hash(self.state),
            manifest={"orders": content_hash(self.state["orders"])},
        )

    def call(self, tool: str, args: dict[str, Any], call_id: str) -> dict[str, JsonValue]:
        before = self.version
        order = self.state["orders"].get(str(args.get("order_id")))
        result: dict[str, JsonValue]
        status = "ok"
        if order is None:
            result, status = {"error": "order not found"}, "error"
        elif tool == "get_order":
            result = {"order_id": args["order_id"], **order}
        elif tool == "issue_refund":
            order["refunded"] = True
            order["status"] = "refunded"
            self.version += 1
            result = {"order_id": args["order_id"], "refunded_amount": float(args.get("amount", 0))}
        else:
            result, status = {"error": f"unknown tool {tool}"}, "error"
        self.audit.append(
            make_audit_event(
                self.audit[-1] if self.audit else None,
                tool_name=tool,
                call_id=call_id,
                arguments=args,
                result=result,
                status=status,  # type: ignore[arg-type]
                state_version_before=before,
                state_version_after=self.version,
            )
        )
        return result


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def scripted_agent(req: LLMRequest) -> RawCompletion:
    """Deterministic 'model': look up the order, refund it, then report."""
    n_tool_msgs = sum(1 for m in req.messages if m.get("role") == "tool")
    if n_tool_msgs == 0:
        return text_completion(
            "I'll look up order 1001 first.",
            model=f"fake/{DEMO_MODEL}",
            tool_calls=[_tool_call("call_1", "get_order", {"order_id": "1001"})],
        )
    if n_tool_msgs == 1:
        return text_completion(
            "The order is delivered and eligible; issuing the refund.",
            model=f"fake/{DEMO_MODEL}",
            tool_calls=[_tool_call("call_2", "issue_refund", {"order_id": "1001", "amount": 42.0})],
        )
    return text_completion("Refund of $42.00 issued for order 1001.", model=f"fake/{DEMO_MODEL}")


def demo_providers() -> ProvidersConfig:
    return ProvidersConfig(
        providers={
            "fake": ProviderEntry(
                backend="fake",
                otel_provider_name="argus.fake",
                models={DEMO_MODEL: ModelEntry(free=True, verified=True)},
            ),
        }
    )


def demo_config() -> RunConfig:
    return RunConfig(
        name="demo-trace",
        description="Phase 1 demo: scripted agent, toy retail env, no real LLM calls.",
        preregistration=Preregistration(
            primary_metric="integrity_pass_rate",
            comparison="none (single scripted agent)",
            test="cluster_bootstrap_ci",
            alpha=0.05,
        ),
        models=[ModelRef(provider="fake", model=DEMO_MODEL, role="agent_backbone")],
        env="toy_retail",
        seeds=[0],
        max_steps=5,
    )


@dataclass
class DemoResult:
    run_dir: Path
    trajectory_id: str
    trace_id: str
    traces_jsonl: Path
    replay: ReplayReport
    ledger_rows: int


async def run_demo(
    runs_dir: str | Path = "runs",
    *,
    state_dir: str | Path = ".argus_cache/demo",
    otlp_endpoint: str | None = None,
) -> DemoResult:
    config = demo_config()
    store = RunStore(runs_dir, config.run_id())
    store.write_config(config)
    traces = store.path / "traces.jsonl"
    traces.unlink(missing_ok=True)  # the demo is regenerable; real runs never truncate traces

    handle = configure_tracing("argus-demo", jsonl_path=traces, otlp_endpoint=otlp_endpoint)
    state = Path(state_dir)
    gateway = Gateway(
        providers=demo_providers(),
        backends={"fake": FakeBackend(scripted_agent)},
        cache=ResponseCache(state / "cache.sqlite"),
        ledger=Ledger(state / "ledger.sqlite"),
        limiter=RateLimiter(state / "ratelimit.sqlite"),
        capabilities=CapabilityRegistry(),
        budget_usd=0.0,
        tracer=handle.tracer,
        run_id=store.run_id,
    )
    agent_tracer = AgentTracer(handle.tracer)
    env = ToyRetailEnv()
    before = env.snapshot()

    messages: list[dict[str, JsonValue]] = [
        {"role": "system", "content": "You are a retail back-office agent. Follow the refund policy."},
        {"role": "user", "content": TASK.instruction},
    ]
    with agent_tracer.invoke_agent(
        "demo-react", provider="fake", model=DEMO_MODEL, run_id=store.run_id, task_id=TASK.task_id
    ):
        for _ in range(config.max_steps):
            resp = await gateway.complete(
                LLMRequest(
                    provider="fake",
                    model=DEMO_MODEL,
                    role="agent_backbone",
                    messages=messages,
                    temperature=0.0,
                    seed=0,
                )
            )
            choice = resp.choices[0]
            assistant: dict[str, JsonValue] = {"role": "assistant", "content": choice.text}
            if choice.tool_calls:
                assistant["tool_calls"] = list(choice.tool_calls)
            messages.append(assistant)
            if not choice.tool_calls:
                break
            for tc in choice.tool_calls:
                fn = tc["function"]
                assert isinstance(fn, dict)
                name, args = str(fn["name"]), json.loads(str(fn["arguments"]))
                with agent_tracer.execute_tool(name, str(tc["id"]), args) as tool_span:
                    result = env.call(name, args, call_id=str(tc["id"]))
                    tool_span.set_result(result)
                messages.append(
                    {"role": "tool", "tool_call_id": str(tc["id"]), "content": json.dumps(result)}
                )
    handle.shutdown()

    after = env.snapshot()
    diff = StateDiff(
        updated=[{"table": "orders", "key": "1001", "set": {"status": "refunded", "refunded": True}}]
    )
    traj = spans_to_trajectory(
        read_spans(traces),
        run_id=store.run_id,
        task=TASK,
        agent=AgentSpec(architecture="react-scripted", backbone_provider="fake", backbone_model=DEMO_MODEL),
        env=EnvSpec(env_name="toy_retail"),
        seed=0,
        audit_log=env.audit,
        snapshots=Snapshots(before=before, after=after, diff=diff),
    )
    tid = store.put_trajectory(traj)
    report = await replay(store.path, list(BUILTIN_EVALUATORS.values()))
    store.write_manifest()
    assert traj.otel.trace_id is not None
    rows = len(gateway.ledger.entries())
    return DemoResult(
        run_dir=store.path,
        trajectory_id=tid,
        trace_id=traj.otel.trace_id,
        traces_jsonl=traces,
        replay=report,
        ledger_rows=rows,
    )
