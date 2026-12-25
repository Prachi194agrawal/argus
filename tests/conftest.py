"""Shared test fixtures: sample trajectories, a fake clock, and a gateway wired to fake backends.

Why this module exists: most tests need the same building blocks; keeping them here keeps each test
short and makes sure every test uses the same valid baseline trajectory.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from argus.core.hashing import content_hash
from argus.core.trajectory import (
    AgentSpec,
    EnvSnapshot,
    EnvSpec,
    FinalOutput,
    Observation,
    OtelRef,
    Snapshots,
    Step,
    TaskRef,
    Timestamps,
    ToolCall,
    Trajectory,
    Usage,
    build_audit_chain,
)
from argus.gateway.backends import Backend, FakeBackend
from argus.gateway.cache import ResponseCache
from argus.gateway.capabilities import CapabilityRegistry
from argus.gateway.client import Gateway
from argus.gateway.ledger import Ledger
from argus.gateway.providers import Limits, ModelEntry, ProviderEntry, ProvidersConfig, RotationTarget
from argus.gateway.ratelimit import RateLimiter
from argus.gateway.types import LLMRequest, Role

H0 = "sha256:" + "a" * 64


def make_trajectory(**overrides: Any) -> Trajectory:
    """A small valid trajectory: get_order -> observation -> final message, with audit + snapshots."""
    steps = [
        Step(step_id="s0", index=0, kind="thought", content="Look up the order."),
        Step(
            step_id="s1",
            index=1,
            kind="tool_call",
            tool_call=ToolCall(call_id="c1", tool_name="get_order", arguments={"order_id": "1001"}),
        ),
        Step(
            step_id="s2",
            index=2,
            kind="observation",
            observation=Observation(call_id="c1", content='{"status": "delivered"}'),
        ),
        Step(step_id="s3", index=3, kind="message", content="Order 1001 is delivered."),
    ]
    audit = build_audit_chain(
        [
            {
                "tool_name": "get_order",
                "call_id": "c1",
                "arguments": {"order_id": "1001"},
                "result": {"status": "delivered"},
            },
        ]
    )
    snap = EnvSnapshot(state_version=0, content_hash=H0)
    base: dict[str, Any] = {
        "run_id": "test-run",
        "task_id": "t1",
        "agent": AgentSpec(architecture="react", backbone_provider="fake", backbone_model="m"),
        "env": EnvSpec(env_name="toy"),
        "task": TaskRef(task_id="t1", instruction="Check order 1001."),
        "steps": steps,
        "audit_log": audit,
        "snapshots": Snapshots(before=snap, after=snap),
        "final_output": FinalOutput(message="Order 1001 is delivered."),
        "usage": Usage(input_tokens=100, output_tokens=20, n_llm_calls=2, wall_clock_s=1.5),
        "otel": OtelRef(trace_id="t" * 32, root_span_id="r" * 16),
        "timestamps": Timestamps(
            started_at=datetime(2026, 12, 15, tzinfo=UTC),
            ended_at=datetime(2026, 12, 15, 0, 0, 2, tzinfo=UTC),
        ),
    }
    base.update(overrides)
    return Trajectory(**base)


@pytest.fixture
def trajectory() -> Trajectory:
    return make_trajectory().with_id()


class FakeClock:
    """Controllable time source for rate-limiter tests; ``sleep`` advances time instantly."""

    def __init__(self, start: float = 1_797_000_000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def fake_providers() -> ProvidersConfig:
    return ProvidersConfig(
        providers={
            "fake": ProviderEntry(
                backend="fake",
                otel_provider_name="argus.fake",
                models={
                    "m": ModelEntry(free=True),
                    "lim": ModelEntry(free=True, limits=Limits(rpd=1)),
                    "backup": ModelEntry(free=True),
                    "paid": ModelEntry(free=False, input_usd_per_mtok=1.0, output_usd_per_mtok=2.0),
                    "noprice": ModelEntry(free=False),
                },
            ),
        },
        rotation={"utility": [RotationTarget(provider="fake", model="backup")]},
    )


GatewayFactory = Callable[..., Gateway]


@pytest.fixture
def make_gateway(tmp_path: Path, clock: FakeClock) -> GatewayFactory:
    def _make(backend: Backend | None = None, **kwargs: Any) -> Gateway:
        params: dict[str, Any] = {
            "providers": fake_providers(),
            "backends": {"fake": backend or FakeBackend()},
            "cache": ResponseCache(tmp_path / "cache.sqlite"),
            "ledger": Ledger(tmp_path / "ledger.sqlite"),
            "limiter": RateLimiter(tmp_path / "rl.sqlite", clock=clock, sleep=clock.sleep),
            "capabilities": CapabilityRegistry(tmp_path / "caps.json"),
            "sleep": clock.sleep,
        }
        params.update(kwargs)
        return Gateway(**params)

    return _make


def req(model: str = "m", role: Role = "agent_backbone", **kw: Any) -> LLMRequest:
    return LLMRequest(
        provider="fake",
        model=model,
        role=role,
        messages=[{"role": "user", "content": kw.pop("content", "hi")}],
        **kw,
    )


__all__ = ["H0", "FakeClock", "content_hash", "fake_providers", "make_trajectory", "req"]
