"""Provider backends: LiteLLM (hosted APIs), native Ollama ``/api/chat``, and a scripted fake.

Why this module exists: the gateway's policies (cache, budget, quotas, tracing) must not depend on
how a provider is reached. Each backend turns an ``LLMRequest`` into a ``RawCompletion`` and maps
provider failures onto ``ProviderError`` (retryable or not).

- ``LiteLLMBackend``: Gemini, Groq, OpenRouter, ... LiteLLM's own retries are disabled
  (``num_retries=0``): the gateway owns retries so every attempt is rate-limited and ledgered.
- ``OllamaBackend``: calls Ollama's native ``/api/chat`` directly, because LiteLLM 1.113.5 does not
  pass ``logprobs``/``top_logprobs`` to Ollama (notes §7, ADR-0003 §8). Fields follow
  docs.ollama.com/api/chat. Not yet verified against a live server (Ollama not installed).
- ``FakeBackend``: deterministic responses for tests and the offline demo; no network.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import httpx

from argus.core.hashing import sha256_hex
from argus.gateway.errors import CapabilityError, ProviderError
from argus.gateway.types import Choice, LLMRequest, RawCompletion, TokenLogprob, TopLogprob

# Use LiteLLM's bundled price map; never fetch it from the network at import (reproducibility).
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


class Backend(Protocol):
    async def complete(self, req: LLMRequest) -> RawCompletion: ...


def parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    """Seconds from a ``retry-after`` header (numeric form only); ``None`` if absent/invalid."""
    if not headers:
        return None
    for k, v in headers.items():
        if k.lower() == "retry-after":
            try:
                return max(0.0, float(v))
            except (TypeError, ValueError):
                return None
    return None


# ----------------------------------------------------------------------------------------- LiteLLM


def _litellm_logprobs(choice: Any) -> list[TokenLogprob] | None:
    lp = getattr(choice, "logprobs", None)
    content = getattr(lp, "content", None) if lp is not None else None
    if not content:
        return None
    out = []
    for t in content:
        tops = [TopLogprob(token=x.token, logprob=float(x.logprob)) for x in (t.top_logprobs or [])]
        out.append(TokenLogprob(token=t.token, logprob=float(t.logprob), top_logprobs=tops))
    return out


def litellm_model_name(prefix: str | None, model: str) -> str:
    return f"{prefix}/{model}" if prefix else model


class LiteLLMBackend:
    def __init__(self, prefixes: Mapping[str, str | None], timeout_s: float = 120.0) -> None:
        self._prefixes = dict(prefixes)
        self._timeout = timeout_s

    async def complete(self, req: LLMRequest) -> RawCompletion:
        import litellm  # slow import; keep it lazy

        kwargs: dict[str, Any] = {
            "model": litellm_model_name(self._prefixes.get(req.provider), req.model),
            "messages": req.messages,
            "max_tokens": req.max_tokens,
            "timeout": self._timeout,
            "num_retries": 0,
        }
        if req.temperature is not None:
            kwargs["temperature"] = req.temperature
        if req.seed is not None:
            kwargs["seed"] = req.seed
        if req.n > 1:
            kwargs["n"] = req.n
        if req.logprobs:
            kwargs["logprobs"] = True
            if req.top_logprobs is not None:
                kwargs["top_logprobs"] = req.top_logprobs
        if req.tools:
            kwargs["tools"] = req.tools
        if req.response_format:
            kwargs["response_format"] = req.response_format
        kwargs.update(req.extra)

        try:
            resp = await litellm.acompletion(**kwargs)
        except litellm.RateLimitError as e:
            headers = getattr(getattr(e, "response", None), "headers", None)
            raise ProviderError(
                str(e), retryable=True, status=429, retry_after=parse_retry_after(headers), rate_limited=True
            ) from e
        except (
            litellm.Timeout,
            litellm.APIConnectionError,
            litellm.InternalServerError,
            litellm.ServiceUnavailableError,
        ) as e:
            raise ProviderError(str(e), retryable=True, status=getattr(e, "status_code", None)) from e
        except (litellm.BadRequestError, litellm.AuthenticationError) as e:
            raise ProviderError(str(e), retryable=False, status=getattr(e, "status_code", None)) from e
        except litellm.APIError as e:
            status = getattr(e, "status_code", None)
            raise ProviderError(str(e), retryable=bool(status and status >= 500), status=status) from e

        choices = []
        for c in resp.choices:
            msg = c.message
            tool_calls = [tc.model_dump() for tc in (getattr(msg, "tool_calls", None) or [])]
            choices.append(
                Choice(
                    text=msg.content,
                    tool_calls=tool_calls,
                    finish_reason=c.finish_reason,
                    logprobs=_litellm_logprobs(c),
                )
            )
        usage = getattr(resp, "usage", None)
        hidden = getattr(resp, "_hidden_params", {}) or {}
        headers = {str(k): str(v) for k, v in (hidden.get("additional_headers") or {}).items()}
        return RawCompletion(
            choices=choices,
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            model_answered=f"{req.provider}/{resp.model or req.model}",
            response_id=getattr(resp, "id", None),
            headers=headers,
        )


def hypothetical_cost(litellm_model: str, input_tokens: int, output_tokens: int) -> float | None:
    """List-price cost from LiteLLM's bundled price map, or ``None`` if the model is unknown."""
    import litellm

    try:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=litellm_model, prompt_tokens=input_tokens, completion_tokens=output_tokens
        )
    except Exception:
        return None
    return float(prompt_cost) + float(completion_cost)


# ----------------------------------------------------------------------------------------- Ollama


def _ollama_logprobs(raw: Any) -> list[TokenLogprob] | None:
    if not raw:
        return None
    out = []
    for t in raw:
        tops = [
            TopLogprob(token=str(x["token"]), logprob=float(x["logprob"]))
            for x in (t.get("top_logprobs") or [])
        ]
        out.append(TokenLogprob(token=str(t["token"]), logprob=float(t["logprob"]), top_logprobs=tops))
    return out


def _with_call_id(tc: dict[str, Any], req: LLMRequest, index: int) -> dict[str, Any]:
    """Ollama returns tool calls without IDs; Argus links tool calls to audit events by ID. Give each call a stable,
    unique ID derived from the request's cache key, so a cached replay produces the same IDs."""
    if not tc.get("id"):
        tc["id"] = "call_" + sha256_hex(f"{req.cache_key()}|{index}")[:12]
    tc.setdefault("type", "function")
    return tc


class OllamaBackend:
    def __init__(
        self, base_url: str, timeout_s: float = 600.0, client: httpx.AsyncClient | None = None
    ) -> None:
        self._base = base_url.rstrip("/")
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def complete(self, req: LLMRequest) -> RawCompletion:
        if req.n > 1:
            raise CapabilityError("Ollama has no `n` parameter; send separate samples (sample_index)")
        options: dict[str, Any] = {"num_predict": req.max_tokens}
        if req.temperature is not None:
            options["temperature"] = req.temperature
        if req.seed is not None:
            options["seed"] = req.seed
        payload: dict[str, Any] = {
            "model": req.model,
            "messages": req.messages,
            "stream": False,
            "options": options,
        }
        if req.logprobs:
            payload["logprobs"] = True
            if req.top_logprobs is not None:
                payload["top_logprobs"] = req.top_logprobs
        if req.tools:
            payload["tools"] = req.tools
        if req.response_format and req.response_format.get("type") == "json_object":
            payload["format"] = "json"
        payload.update(req.extra)

        try:
            r = await self._client.post(f"{self._base}/api/chat", json=payload)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            raise ProviderError(f"ollama transport error: {e}", retryable=True) from e
        if r.status_code == 429:
            raise ProviderError(
                "ollama 429",
                retryable=True,
                status=429,
                retry_after=parse_retry_after(dict(r.headers)),
                rate_limited=True,
            )
        if r.status_code >= 500:
            raise ProviderError(
                f"ollama {r.status_code}: {r.text[:200]}", retryable=True, status=r.status_code
            )
        if r.status_code >= 400:
            raise ProviderError(
                f"ollama {r.status_code}: {r.text[:200]}", retryable=False, status=r.status_code
            )

        data = r.json()
        msg = data.get("message") or {}
        tool_calls = [_with_call_id(json.loads(json.dumps(tc)), req, i) for i, tc in enumerate(msg.get("tool_calls") or [])]
        choice = Choice(
            text=msg.get("content"),
            tool_calls=tool_calls,
            finish_reason=data.get("done_reason"),
            logprobs=_ollama_logprobs(data.get("logprobs")),
        )
        return RawCompletion(
            choices=[choice],
            input_tokens=int(data.get("prompt_eval_count") or 0),
            output_tokens=int(data.get("eval_count") or 0),
            model_answered=f"{req.provider}/{data.get('model') or req.model}",
        )

    async def aclose(self) -> None:
        await self._client.aclose()


# ----------------------------------------------------------------------------------------- TypeSafe (Jev)


class TypeSafeBackend:
    """TypeSafe AI's System One decision API (Jev): ``POST {base}/v1/systemone`` (docs.typesafe.ai, read 2026-12-15).

    Jev doesn't chat: it answers typed questions about a *state* with calibrated probabilities. The gateway still
    carries it as an ``LLMRequest`` so caching, budget, quotas, ledger and tracing apply unchanged: the last
    message's content is the JSON body ``{"state": ..., "questions": ...}``, and the reply text is the JSON
    ``{"model": ..., "answers": ...}`` from the API. Use ``Gateway.decide`` rather than building requests by hand.
    """

    def __init__(
        self,
        base_url: str = "https://api.typesafe.ai",
        *,
        api_key_env: str = "TYPESAFE_API_KEY",
        timeout_s: float = 60.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._key_env = api_key_env
        self._client = client or httpx.AsyncClient(timeout=timeout_s)

    async def complete(self, req: LLMRequest) -> RawCompletion:
        key = os.environ.get(self._key_env, "")
        if not key:
            raise ProviderError(f"{self._key_env} is not set", retryable=False)
        try:
            body = json.loads(str(req.messages[-1].get("content") or ""))
        except json.JSONDecodeError as e:
            raise ProviderError(
                "TypeSafe request body must be JSON {state, questions}", retryable=False
            ) from e
        payload = {"model": req.model, "state": body.get("state"), "questions": body.get("questions")}
        try:
            r = await self._client.post(
                f"{self._base}/v1/systemone", json=payload, headers={"Authorization": f"Bearer {key}"}
            )
        except (httpx.TimeoutException, httpx.TransportError) as e:
            raise ProviderError(f"typesafe transport error: {e}", retryable=True) from e
        if r.status_code == 429:
            raise ProviderError(
                "typesafe 429",
                retryable=True,
                status=429,
                retry_after=parse_retry_after(dict(r.headers)),
                rate_limited=True,
            )
        if r.status_code >= 500:
            raise ProviderError(
                f"typesafe {r.status_code}: {r.text[:200]}", retryable=True, status=r.status_code
            )
        if r.status_code >= 400:
            raise ProviderError(
                f"typesafe {r.status_code}: {r.text[:200]}", retryable=False, status=r.status_code
            )
        data = r.json()
        usage = data.get("usage") or {}
        text = json.dumps({"model": data.get("model"), "answers": data.get("answers") or {}}, sort_keys=True)
        return RawCompletion(
            choices=[Choice(text=text, finish_reason="stop")],
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            model_answered=f"{req.provider}/{data.get('model') or req.model}",
        )

    async def aclose(self) -> None:
        await self._client.aclose()


# ----------------------------------------------------------------------------------------- Fake

Responder = Callable[[LLMRequest], RawCompletion]


class FakeBackend:
    """Scripted backend. Raises queued errors first, then answers via ``responder`` or a queue."""

    def __init__(
        self,
        responder: Responder | None = None,
        *,
        script: Sequence[RawCompletion] = (),
        errors: Sequence[Exception] = (),
    ) -> None:
        self._responder = responder
        self._script = list(script)
        self._errors = list(errors)
        self.calls: list[LLMRequest] = []

    async def complete(self, req: LLMRequest) -> RawCompletion:
        self.calls.append(req)
        if self._errors:
            raise self._errors.pop(0)
        if self._script:
            return self._script.pop(0)
        if self._responder is not None:
            return self._responder(req)
        return RawCompletion(
            choices=[Choice(text="ok", finish_reason="stop")],
            input_tokens=10,
            output_tokens=1,
            model_answered=req.target,
        )


def text_completion(
    text: str,
    *,
    model: str = "fake/fake-model",
    input_tokens: int = 10,
    output_tokens: int = 5,
    tool_calls: list[dict[str, Any]] | None = None,
    logprobs: list[TokenLogprob] | None = None,
) -> RawCompletion:
    """Convenience constructor for scripted fake responses."""
    finish = "tool_calls" if tool_calls else "stop"
    return RawCompletion(
        choices=[Choice(text=text, tool_calls=tool_calls or [], finish_reason=finish, logprobs=logprobs)],
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model_answered=model,
    )
