"""Backends: LiteLLM argument mapping/error mapping, native Ollama /api/chat, fake backend."""

from __future__ import annotations

import json
from typing import Any

import httpx
import litellm
import pytest

from argus.gateway.backends import (
    FakeBackend,
    LiteLLMBackend,
    OllamaBackend,
    hypothetical_cost,
    parse_retry_after,
    text_completion,
)
from argus.gateway.errors import CapabilityError, ProviderError
from tests.conftest import req

HTTP_REQ = httpx.Request("POST", "https://example.invalid")


def model_response() -> Any:
    return litellm.ModelResponse(
        id="r1",
        model="openai/gpt-oss-120b",
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "4"},
                "logprobs": {
                    "content": [
                        {
                            "token": "4",
                            "logprob": -0.1,
                            "bytes": None,
                            "top_logprobs": [
                                {"token": "4", "logprob": -0.1, "bytes": None},
                                {"token": "5", "logprob": -2.4, "bytes": None},
                            ],
                        }
                    ]
                },
            }
        ],
        usage={"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13},
    )


async def test_litellm_maps_arguments_and_parses_logprobs(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return model_response()

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    backend = LiteLLMBackend({"fake": "groq"})
    raw = await backend.complete(
        req(
            temperature=0.0,
            seed=3,
            n=2,
            logprobs=True,
            top_logprobs=2,
            tools=[{"type": "function"}],
            response_format={"type": "json_object"},
            extra={"top_p": 0.9},
        )
    )
    assert seen["model"] == "groq/m" and seen["num_retries"] == 0
    assert seen["logprobs"] is True and seen["top_logprobs"] == 2 and seen["seed"] == 3 and seen["n"] == 2
    assert seen["top_p"] == 0.9 and seen["tools"] == [{"type": "function"}]
    assert raw.input_tokens == 12 and raw.output_tokens == 1 and raw.response_id == "r1"
    lp = raw.choices[0].logprobs
    assert lp is not None and lp[0].top_logprobs[1].token == "5"


@pytest.mark.parametrize(
    ("exc", "retryable", "rate_limited", "retry_after"),
    [
        (
            litellm.RateLimitError(
                "rl",
                llm_provider="groq",
                model="m",
                response=httpx.Response(429, headers={"retry-after": "3"}, request=HTTP_REQ),
            ),
            True,
            True,
            3.0,
        ),
        (litellm.Timeout("t", model="m", llm_provider="groq"), True, False, None),
        (litellm.BadRequestError("bad", model="m", llm_provider="groq"), False, False, None),
        (litellm.APIError(502, "gw", llm_provider="groq", model="m"), True, False, None),
        (litellm.APIError(418, "teapot", llm_provider="groq", model="m"), False, False, None),
    ],
)
async def test_litellm_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    retryable: bool,
    rate_limited: bool,
    retry_after: float | None,
) -> None:
    async def boom(**_: Any) -> Any:
        raise exc

    monkeypatch.setattr(litellm, "acompletion", boom)
    with pytest.raises(ProviderError) as ei:
        await LiteLLMBackend({}).complete(req())
    assert ei.value.retryable is retryable and ei.value.rate_limited is rate_limited
    assert ei.value.retry_after == retry_after


def ollama(handler: Any) -> OllamaBackend:
    return OllamaBackend(
        "http://ollama:11434/", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )


async def test_ollama_payload_and_logprobs() -> None:
    sent: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        assert request.url.path == "/api/chat"
        return httpx.Response(
            200,
            json={
                "model": "qwen-judge",
                "message": {"role": "assistant", "content": "4"},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 50,
                "eval_count": 1,
                "logprobs": [
                    {
                        "token": "4",
                        "logprob": -0.2,
                        "bytes": [52],
                        "top_logprobs": [
                            {"token": "4", "logprob": -0.2, "bytes": [52]},
                            {"token": "3", "logprob": -1.9, "bytes": [51]},
                        ],
                    }
                ],
            },
        )

    b = ollama(handler)
    raw = await b.complete(
        req(
            temperature=0.0,
            seed=1,
            logprobs=True,
            top_logprobs=2,
            max_tokens=3,
            response_format={"type": "json_object"},
            tools=[{"type": "function"}],
        )
    )
    assert sent["logprobs"] is True and sent["top_logprobs"] == 2 and sent["stream"] is False
    assert sent["options"] == {"num_predict": 3, "temperature": 0.0, "seed": 1} and sent["format"] == "json"
    assert raw.model_answered == "fake/qwen-judge" and raw.input_tokens == 50
    lp = raw.choices[0].logprobs
    assert lp is not None and [t.token for t in lp[0].top_logprobs] == ["4", "3"]
    await b.aclose()


@pytest.mark.parametrize(
    ("status", "retryable", "rate_limited"), [(429, True, True), (503, True, False), (404, False, False)]
)
async def test_ollama_http_errors(status: int, retryable: bool, rate_limited: bool) -> None:
    b = ollama(lambda r: httpx.Response(status, text="nope"))
    with pytest.raises(ProviderError) as ei:
        await b.complete(req())
    assert ei.value.retryable is retryable and ei.value.rate_limited is rate_limited


async def test_ollama_transport_error_and_n() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    b = ollama(handler)
    with pytest.raises(ProviderError) as ei:
        await b.complete(req())
    assert ei.value.retryable
    with pytest.raises(CapabilityError):
        await b.complete(req(n=2))
    plain = ollama(lambda r: httpx.Response(200, json={"message": {"content": "x"}}))
    out = await plain.complete(req())
    assert out.choices[0].logprobs is None and out.model_answered == "fake/m"


def test_parse_retry_after() -> None:
    assert parse_retry_after({"Retry-After": "2.5"}) == 2.5
    assert parse_retry_after({"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}) is None
    assert parse_retry_after(None) is None and parse_retry_after({"x": "1"}) is None


def test_hypothetical_cost() -> None:
    known = hypothetical_cost("groq/openai/gpt-oss-120b", 1000, 100)
    assert known is not None and known > 0
    assert hypothetical_cost("nonexistent-provider/model-xyz", 10, 10) is None


async def test_fake_backend_modes() -> None:
    b = FakeBackend(script=[text_completion("one")], errors=[ProviderError("e", retryable=True)])
    with pytest.raises(ProviderError):
        await b.complete(req())
    assert (await b.complete(req())).choices[0].text == "one"
    assert (await b.complete(req())).choices[0].text == "ok"
    assert len(b.calls) == 3
    tc = text_completion("x", tool_calls=[{"id": "c"}])
    assert tc.choices[0].finish_reason == "tool_calls"


async def test_ollama_tool_calls_get_stable_ids() -> None:
    body = {"model": "m", "message": {"role": "assistant", "content": "",
                                      "tool_calls": [{"function": {"name": "get_order", "arguments": {"order_id": "W1"}}},
                                                     {"function": {"name": "get_policy", "arguments": {}}}]}}
    b = ollama(lambda r: httpx.Response(200, json=body))
    one = await b.complete(req())
    two = await b.complete(req())
    ids = [tc["id"] for tc in one.choices[0].tool_calls]  # type: ignore[index]
    assert len(set(ids)) == 2 and all(str(i).startswith("call_") for i in ids)
    assert ids == [tc["id"] for tc in two.choices[0].tool_calls]  # type: ignore[index]
    assert one.choices[0].tool_calls[0]["type"] == "function"  # type: ignore[index]
