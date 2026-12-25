"""Gateway client: caching, retries/backoff, budget guard, offline mode, role-based rotation, tracing."""

from __future__ import annotations

import json

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from argus.gateway.backends import FakeBackend, text_completion
from argus.gateway.capabilities import ModelCapabilities
from argus.gateway.errors import (
    BudgetExceeded,
    CacheMiss,
    CapabilityError,
    ForbiddenRole,
    ProviderError,
    QuotaExhausted,
)
from argus.gateway.types import Choice, RawCompletion, TokenLogprob, TopLogprob
from argus.tracing.setup import configure_tracing
from tests.conftest import FakeClock, GatewayFactory, req


async def test_success_then_cache_hit(make_gateway: GatewayFactory) -> None:
    backend = FakeBackend()
    gw = make_gateway(backend)
    r1 = await gw.complete(req())
    r2 = await gw.complete(req(role="judge"))  # role is not part of the cache key
    assert r1.text == "ok" and not r1.cached
    assert r2.cached and r2.cost_usd == 0.0 and r2.latency_s == 0.0
    assert len(backend.calls) == 1
    assert [e.status for e in gw.ledger.entries()] == ["ok", "cache_hit"]


async def test_retry_with_backoff_then_success(make_gateway: GatewayFactory, clock: FakeClock) -> None:
    backend = FakeBackend(
        errors=[ProviderError("503", retryable=True, status=503), ProviderError("timeout", retryable=True)]
    )
    gw = make_gateway(backend, base_delay_s=1.0)
    r = await gw.complete(req())
    assert r.text == "ok"
    assert len(clock.sleeps) == 2
    assert 0.5 <= clock.sleeps[0] <= 1.5 and 1.0 <= clock.sleeps[1] <= 3.0  # exponential with jitter
    assert [e.status for e in gw.ledger.entries()] == ["error", "error", "ok"]


async def test_retry_after_is_honoured_and_capped(make_gateway: GatewayFactory, clock: FakeClock) -> None:
    gw = make_gateway(FakeBackend(errors=[ProviderError("429", retryable=True, status=429, retry_after=7.0)]))
    await gw.complete(req())
    assert clock.sleeps == [7.0]
    gw2 = make_gateway(
        FakeBackend(errors=[ProviderError("429", retryable=True, retry_after=3600)]), max_delay_s=60
    )
    with pytest.raises(QuotaExhausted, match="retry after"):
        await gw2.complete(req(content="other"))


async def test_non_retryable_and_exhausted_attempts(make_gateway: GatewayFactory) -> None:
    gw = make_gateway(FakeBackend(errors=[ProviderError("bad request", retryable=False, status=400)]))
    with pytest.raises(ProviderError, match="bad request"):
        await gw.complete(req())
    errs = [ProviderError("down", retryable=True) for _ in range(3)]
    gw = make_gateway(FakeBackend(errors=errs), max_attempts=3)
    with pytest.raises(ProviderError, match="down"):
        await gw.complete(req(content="x"))


async def test_budget_guard_blocks_before_calling(make_gateway: GatewayFactory) -> None:
    backend = FakeBackend()
    gw = make_gateway(backend, budget_usd=0.0)
    with pytest.raises(BudgetExceeded, match="exceeds budget"):
        await gw.complete(req(model="paid"))
    with pytest.raises(BudgetExceeded, match="price unknown"):
        await gw.complete(req(model="noprice"))
    with pytest.raises(BudgetExceeded, match="price unknown"):
        await gw.complete(req(model="not-in-config"))
    assert backend.calls == []


async def test_paid_model_cost_recorded_when_budget_allows(make_gateway: GatewayFactory) -> None:
    gw = make_gateway(
        FakeBackend(script=[text_completion("x", input_tokens=1_000_000, output_tokens=0)]), budget_usd=5.0
    )
    r = await gw.complete(req(model="paid", max_tokens=10))
    assert r.cost_usd == pytest.approx(1.0)
    assert gw.ledger.total_cost() == pytest.approx(1.0)


async def test_offline_mode(make_gateway: GatewayFactory) -> None:
    gw = make_gateway()
    await gw.complete(req())
    gw.offline = True
    assert (await gw.complete(req())).cached
    with pytest.raises(CacheMiss):
        await gw.complete(req(content="never seen"))


async def test_forbidden_role(make_gateway: GatewayFactory) -> None:
    gw = make_gateway(forbidden_roles=frozenset({"agent_backbone"}))
    with pytest.raises(ForbiddenRole):
        await gw.complete(req(role="agent_backbone"))
    assert (await gw.complete(req(role="judge"))).text == "ok"


async def test_utility_rotates_on_daily_quota(make_gateway: GatewayFactory) -> None:
    backend = FakeBackend(responder=lambda r: text_completion(r.model, model=r.target))
    gw = make_gateway(backend)
    await gw.complete(req(model="lim", role="utility", content="first"))  # uses the only daily request
    r = await gw.complete(req(model="lim", role="utility", content="second"))
    assert r.text == "backup" and r.rotated_from == "fake/lim"
    assert gw.ledger.entries()[-1].rotated_from == "fake/lim"


@pytest.mark.parametrize("role", ["agent_backbone", "judge"])
async def test_backbone_and_judge_never_rotate(make_gateway: GatewayFactory, role: str) -> None:
    gw = make_gateway()
    await gw.complete(req(model="lim", role=role, content="first"))  # type: ignore[arg-type]
    with pytest.raises(QuotaExhausted, match="daily request limit"):
        await gw.complete(req(model="lim", role=role, content="second"))  # type: ignore[arg-type]


async def test_utility_rotates_after_repeated_429(make_gateway: GatewayFactory) -> None:
    errs = [ProviderError("429", retryable=True, rate_limited=True) for _ in range(2)]
    backend = FakeBackend(errors=errs, responder=lambda r: text_completion(r.model, model=r.target))
    gw = make_gateway(backend, max_attempts=2)
    r = await gw.complete(req(role="utility"))
    assert r.rotated_from == "fake/m" and r.text == "backup"


async def test_logprobs_require_capability_and_pass_through(make_gateway: GatewayFactory) -> None:
    lp = [
        TokenLogprob(
            token="4",
            logprob=-0.1,
            top_logprobs=[TopLogprob(token="4", logprob=-0.1), TopLogprob(token="5", logprob=-2.3)],
        )
    ]
    gw = make_gateway(FakeBackend(script=[text_completion("4", logprobs=lp)]))
    with pytest.raises(CapabilityError, match="unknown"):
        await gw.complete(req(logprobs=True, top_logprobs=2))
    gw.capabilities.set(
        "fake", "m", ModelCapabilities(supports_logprobs=True, max_top_logprobs=5, source="config")
    )
    r = await gw.complete(req(logprobs=True, top_logprobs=2))
    assert r.choices[0].logprobs == lp


async def test_probe_capabilities(make_gateway: GatewayFactory) -> None:
    lp = [TokenLogprob(token="7", logprob=-0.01, top_logprobs=[TopLogprob(token="7", logprob=-0.01)])]
    gw = make_gateway(FakeBackend(script=[text_completion("7", logprobs=lp), text_completion("7")]))
    caps = await gw.probe_capabilities("fake", "m", top_logprobs=1)
    assert caps.supports_logprobs is True and caps.source == "probe" and caps.max_top_logprobs == 1
    caps2 = await gw.probe_capabilities("fake", "backup", top_logprobs=1)
    assert caps2.supports_logprobs is False
    gw3 = make_gateway(
        FakeBackend(errors=[ProviderError("logprobs unsupported", retryable=False, status=400)])
    )
    caps3 = await gw3.probe_capabilities("fake", "lim")
    assert caps3.supports_logprobs is False and "rejected" in caps3.notes


async def test_inference_span_follows_semconv(make_gateway: GatewayFactory) -> None:
    handle = configure_tracing(in_memory=True)
    assert isinstance(handle.memory, InMemorySpanExporter)
    tool_call = {"id": "c1", "type": "function", "function": {"name": "get_order", "arguments": '{"id": 1}'}}
    backend = FakeBackend(
        script=[
            RawCompletion(
                choices=[Choice(text="looking", tool_calls=[tool_call], finish_reason="tool_calls")],
                input_tokens=11,
                output_tokens=3,
                model_answered="fake/m",
                response_id="resp-1",
            )
        ]
    )
    gw = make_gateway(backend, tracer=handle.tracer, run_id="run-x")
    await gw.complete(req(temperature=0.0, seed=1, n=1))
    (span,) = handle.memory.get_finished_spans()
    a = dict(span.attributes or {})
    assert span.name == "chat m"
    assert a["gen_ai.operation.name"] == "chat" and a["gen_ai.provider.name"] == "argus.fake"
    assert a["gen_ai.usage.input_tokens"] == 11 and a["gen_ai.usage.output_tokens"] == 3
    assert a["gen_ai.response.id"] == "resp-1" and a["argus.run_id"] == "run-x"
    assert json.loads(str(a["gen_ai.input.messages"]))[0]["parts"][0] == {"type": "text", "content": "hi"}
    out = json.loads(str(a["gen_ai.output.messages"]))[0]
    assert out["parts"][1] == {"type": "tool_call", "id": "c1", "name": "get_order", "arguments": {"id": 1}}
    handle.shutdown()


async def test_error_span_status(make_gateway: GatewayFactory) -> None:
    handle = configure_tracing(in_memory=True)
    assert handle.memory is not None
    gw = make_gateway(
        FakeBackend(errors=[ProviderError("bad", retryable=False, status=400)]),
        tracer=handle.tracer,
        capture_content=False,
    )
    with pytest.raises(ProviderError):
        await gw.complete(req(n=2))
    (span,) = handle.memory.get_finished_spans()
    attrs = dict(span.attributes or {})
    assert span.status.status_code.name == "ERROR" and attrs["error.type"] == "400"
    assert "gen_ai.input.messages" not in attrs and attrs["gen_ai.request.choice.count"] == 2
