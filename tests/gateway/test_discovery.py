"""Provider discovery: model lists, rate-limit header parsing, and the uncached limits probe."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from argus.gateway.backends import FakeBackend
from argus.gateway.discovery import (
    DiscoveryError,
    discover,
    list_models,
    normalise_headers,
    parse_duration_s,
    parse_groq_rate_headers,
)
from argus.gateway.errors import BudgetExceeded
from argus.gateway.providers import ModelEntry, ProviderEntry, ProvidersConfig
from argus.gateway.types import Choice, RawCompletion
from tests.conftest import GatewayFactory, req

# Header names and example values from console.groq.com/docs/rate-limits (checked 2026-12-15).
GROQ_HEADERS = {
    "x-ratelimit-limit-requests": "14400",
    "x-ratelimit-limit-tokens": "18000",
    "x-ratelimit-remaining-requests": "14370",
    "x-ratelimit-remaining-tokens": "17997",
    "x-ratelimit-reset-requests": "2m59.56s",
    "x-ratelimit-reset-tokens": "7.66s",
}


def client(routes: dict[str, tuple[int, Any]], seen: list[httpx.Request] | None = None) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        status, body = routes[str(request.url)]
        return httpx.Response(status, json=body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("2m59.56s", 179.56),
        ("7.66s", 7.66),
        ("1h2m3s", 3723.0),
        ("250ms", 0.25),
        ("12", 12.0),
        ("", None),
        (None, None),
        ("3x", None),
        ("1.2.3s", None),
    ],
)
def test_parse_duration(text: str | None, seconds: float | None) -> None:
    got = parse_duration_s(text)
    assert got == pytest.approx(seconds) if seconds is not None else got is None


def test_groq_headers_and_litellm_prefix() -> None:
    lim = parse_groq_rate_headers(GROQ_HEADERS)
    assert (lim.rpd, lim.tpm, lim.rpm, lim.tpd) == (14400, 18000, None, None)
    assert lim.reset_requests_s == pytest.approx(179.56) and lim.remaining_requests_day == 14370
    # LiteLLM can send both the plain and the "llm_provider-" copy; the raw provider copy wins.
    mixed = {"X-RateLimit-Limit-Requests": "1", "llm_provider-x-ratelimit-limit-requests": "100"}
    assert normalise_headers(mixed) == {"x-ratelimit-limit-requests": "100"}
    assert parse_groq_rate_headers({"x-ratelimit-limit-requests": "n/a"}).rpd is None


async def test_list_models_per_provider() -> None:
    seen: list[httpx.Request] = []
    c = client(
        {
            "https://api.groq.com/openai/v1/models": (
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": "openai/gpt-oss-120b", "context_window": 131072},
                        {"id": "llama-3.1-8b-instant"},
                        {"x": 1},
                    ],
                },
            ),
            "https://openrouter.ai/api/v1/models": (
                200,
                {
                    "data": [
                        {
                            "id": "z-ai/glm-5.3:free",
                            "context_length": 1048576,
                            "supported_parameters": ["tools"],
                        },
                        {"id": "~z-ai/glm-latest:free", "supported_parameters": ["tools", "logprobs"]},
                        {"id": "paid/model", "context_length": 1},
                    ]
                },
            ),
            "https://generativelanguage.googleapis.com/v1beta/models": (
                200,
                {
                    "models": [
                        {
                            "name": "models/gemini-2.5-flash-lite",
                            "inputTokenLimit": 1048576,
                            "outputTokenLimit": 65536,
                            "supportedGenerationMethods": ["generateContent", "countTokens"],
                        },
                        {"name": "models/text-embedding-004", "supportedGenerationMethods": ["embedContent"]},
                    ]
                },
            ),
        },
        seen,
    )
    groq = await list_models("groq", "gk", c)
    assert [m.model_id for m in groq] == ["llama-3.1-8b-instant", "openai/gpt-oss-120b"]
    assert groq[1].context_length == 131072
    orr = await list_models("openrouter", None, c)  # public endpoint: no key needed
    assert [(m.model_id, m.is_alias, m.supports_logprobs) for m in orr] == [
        ("z-ai/glm-5.3:free", False, False),
        ("~z-ai/glm-latest:free", True, True),
    ]
    gem = await list_models("gemini", "gk2", c)
    assert [(m.model_id, m.output_token_limit) for m in gem] == [("gemini-2.5-flash-lite", 65536)]
    assert seen[0].headers["authorization"] == "Bearer gk"
    assert "authorization" not in seen[1].headers
    assert seen[2].headers["x-goog-api-key"] == "gk2"


async def test_list_models_errors() -> None:
    c = client(
        {
            "https://api.groq.com/openai/v1/models": (401, {"error": "invalid key"}),
            "https://openrouter.ai/api/v1/models": (200, {"nope": []}),
            "https://generativelanguage.googleapis.com/v1beta/models": (200, {"data": []}),
        }
    )
    with pytest.raises(DiscoveryError, match="HTTP 401") as ei:
        await list_models("groq", "secret-key-value", c)
    assert "secret-key-value" not in str(ei.value)  # the key is never echoed
    with pytest.raises(DiscoveryError, match="no 'data' list"):
        await list_models("openrouter", None, c)
    with pytest.raises(DiscoveryError, match="no 'models' list"):
        await list_models("gemini", "k", c)
    with pytest.raises(DiscoveryError, match="API key not set"):
        await list_models("groq", None, c)
    with pytest.raises(DiscoveryError, match="not supported"):
        await list_models("ollama", "k", c)

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    with pytest.raises(DiscoveryError, match="ConnectError"):
        await list_models("openrouter", None, httpx.AsyncClient(transport=httpx.MockTransport(boom)))


async def test_discover_openrouter_key_limits() -> None:
    c = client(
        {
            "https://openrouter.ai/api/v1/models": (200, {"data": []}),
            "https://openrouter.ai/api/v1/key": (
                200,
                {
                    "data": {
                        "label": "x",
                        "is_free_tier": True,
                        "free_model_daily_requests": {"used": 3, "limit": 50, "remaining": 47},
                    }
                },
            ),
        }
    )
    with_key = await discover("openrouter", api_key="k", client=c)
    assert with_key.limits["*"].rpd == 50 and with_key.limits["*"].remaining_requests_day == 47
    without = await discover("openrouter", api_key=None, client=c)
    assert without.limits == {} and "not set" in without.notes[0]
    bad = client(
        {
            "https://openrouter.ai/api/v1/models": (200, {"data": []}),
            "https://openrouter.ai/api/v1/key": (200, {"oops": 1}),
        }
    )
    with pytest.raises(DiscoveryError, match="/key"):
        await discover("openrouter", api_key="k", client=bad)
    with pytest.raises(DiscoveryError, match="not supported"):
        await discover("fake", api_key=None, client=c)


def raw_with_headers(headers: dict[str, str]) -> RawCompletion:
    return RawCompletion(
        choices=[Choice(text="7")], input_tokens=5, output_tokens=1, model_answered="fake/m", headers=headers
    )


async def test_probe_limits_bypasses_cache_and_headers_are_not_cached(make_gateway: GatewayFactory) -> None:
    backend = FakeBackend(responder=lambda r: raw_with_headers(GROQ_HEADERS))
    gw = make_gateway(backend)
    first = await gw.complete(req())
    assert first.headers == GROQ_HEADERS  # live response carries headers
    assert (await gw.complete(req())).headers == {}  # cache hit: headers stripped, never stale
    p1 = await gw.probe_limits("fake", "m")
    p2 = await gw.probe_limits("fake", "m")
    assert not p1.cached and not p2.cached and p2.headers == GROQ_HEADERS
    assert len(backend.calls) == 3  # 1 normal + 2 probes; the probes never hit the cache
    with pytest.raises(BudgetExceeded):
        await gw.probe_limits("fake", "noprice")  # unknown price -> refused, no request sent
    assert len(backend.calls) == 3


async def test_discover_with_probes(make_gateway: GatewayFactory) -> None:
    cfg = ProvidersConfig(
        providers={
            name: ProviderEntry(backend="fake", otel_provider_name=name, models={"m": ModelEntry(free=True)})
            for name in ("groq", "gemini")
        }
    )
    backend = FakeBackend(
        responder=lambda r: raw_with_headers(
            {**GROQ_HEADERS, "x-goog-quota-user": "q", "content-type": "json"}
        )
    )
    gw = make_gateway(backend, providers=cfg)
    c = client(
        {
            "https://api.groq.com/openai/v1/models": (200, {"data": [{"id": "m"}]}),
            "https://generativelanguage.googleapis.com/v1beta/models": (200, {"models": []}),
        }
    )
    groq = await discover("groq", api_key="k", client=c, gateway=gw, probe_models=["m"])
    assert groq.limits["m"].rpd == 14400 and "answered by fake/m" in groq.notes[-1]
    gem = await discover("gemini", api_key="k", client=c, gateway=gw, probe_models=["m"])
    assert "AI Studio" in gem.notes[0] and "x-goog-quota-user" in gem.limits["m"].source
    assert "content-type" not in gem.limits["m"].source
    with pytest.raises(DiscoveryError, match="needs a gateway"):
        await discover("groq", api_key="k", client=c, probe_models=["m"])
