"""Discover real model IDs and free-tier limits from the providers themselves (ADR-0006, ADR-0007).

Why this module exists: published free-tier limits are vague or missing (Groq's page is ambiguous,
Google's lists no text-model numbers), and free model lists change often. Before any model ID or limit in
``configs/providers.yaml`` is marked ``verified: true``, it must be checked against the provider. This module
asks each provider what it actually offers and records the answer as a dated JSON report. It never edits the
config by itself: a person reads the report and updates the YAML.

Sources (checked 2026-12-15):
- Groq: ``GET https://api.groq.com/openai/v1/models`` (Bearer key). Rate-limit headers on every response:
  ``x-ratelimit-limit-requests`` = requests/day, ``x-ratelimit-limit-tokens`` = tokens/minute (plus
  ``remaining-*`` and ``reset-*``), per console.groq.com/docs/rate-limits. RPM and TPD are *not* in headers.
- OpenRouter: ``GET https://openrouter.ai/api/v1/models`` (public) and ``GET /api/v1/key`` (Bearer key), whose
  ``data.free_model_daily_requests`` = ``{used, limit, remaining}``; ``:free`` RPM is not reported.
- Gemini: ``GET https://generativelanguage.googleapis.com/v1beta/models`` with header ``x-goog-api-key`` (the
  header LiteLLM uses). Google documents no rate-limit headers; limits are shown only in AI Studio.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from argus.gateway.errors import GatewayError

GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"

SUPPORTED_PROVIDERS = ("groq", "openrouter", "gemini")


class DiscoveryError(GatewayError):
    """A provider's discovery endpoint failed or returned something we don't understand."""


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    context_length: int | None = None
    output_token_limit: int | None = None
    supports_tools: bool | None = None
    supports_logprobs: bool | None = None  # as *advertised* by the provider; still needs a probe
    is_alias: bool = False  # moving aliases like OpenRouter's "~vendor/x-latest:free": don't pin these


class ObservedLimits(BaseModel):
    """Limits read from a live response. ``None`` means the provider didn't tell us."""

    model_config = ConfigDict(extra="forbid")

    rpm: int | None = None
    rpd: int | None = None
    tpm: int | None = None
    tpd: int | None = None
    remaining_requests_day: int | None = None
    remaining_tokens_minute: int | None = None
    reset_requests_s: float | None = None
    reset_tokens_s: float | None = None
    source: str = ""


class DiscoveryReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    checked_at: float = Field(default_factory=time.time)
    models: list[ModelInfo] = Field(default_factory=list)
    limits: dict[str, ObservedLimits] = Field(default_factory=dict)  # model_id (or "*" for account) -> limits
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------------------------- parsing
def normalise_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Lower-case names and strip LiteLLM's ``llm_provider-`` prefix (it may send both copies of a header)."""
    out: dict[str, str] = {}
    for k, v in headers.items():
        key = k.lower()
        if key.startswith("llm_provider-"):
            out[key.removeprefix("llm_provider-")] = v  # the raw provider value wins
        else:
            out.setdefault(key, v)
    return out


def parse_duration_s(value: str | None) -> float | None:
    """Parse Groq-style durations such as ``2m59.56s``, ``7.66s``, ``1h2m3s`` or ``250ms`` into seconds."""
    if not value:
        return None
    s, total, num = value.strip(), 0.0, ""
    units = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
    i = 0
    try:
        while i < len(s):
            ch = s[i]
            if ch.isdigit() or ch == ".":
                num += ch
                i += 1
                continue
            unit = "ms" if s.startswith("ms", i) else ch
            if unit not in units or not num:
                return None
            total += float(num) * units[unit]
            num = ""
            i += len(unit)
    except ValueError:
        return None
    if num:  # trailing bare number: treat as seconds
        total += float(num)
    return total


def _int(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(str(value)))
    except ValueError:
        return None


def parse_groq_rate_headers(headers: Mapping[str, str]) -> ObservedLimits:
    h = normalise_headers(headers)
    return ObservedLimits(
        rpd=_int(h.get("x-ratelimit-limit-requests")),
        tpm=_int(h.get("x-ratelimit-limit-tokens")),
        remaining_requests_day=_int(h.get("x-ratelimit-remaining-requests")),
        remaining_tokens_minute=_int(h.get("x-ratelimit-remaining-tokens")),
        reset_requests_s=parse_duration_s(h.get("x-ratelimit-reset-requests")),
        reset_tokens_s=parse_duration_s(h.get("x-ratelimit-reset-tokens")),
        source="groq response headers (RPM and TPD are not reported)",
    )


def _data_list(payload: Any, provider: str) -> list[dict[str, Any]]:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise DiscoveryError(f"{provider}: unexpected model-list shape (no 'data' list)")
    return [m for m in data if isinstance(m, dict)]


def parse_groq_models(payload: Any) -> list[ModelInfo]:
    # OpenAI-compatible list; the docs don't spell out fields, so only `id` is required.
    out = []
    for m in _data_list(payload, "groq"):
        if "id" not in m:
            continue
        out.append(ModelInfo(model_id=str(m["id"]), context_length=_int(m.get("context_window"))))
    return sorted(out, key=lambda x: x.model_id)


def parse_openrouter_models(payload: Any, free_only: bool = True) -> list[ModelInfo]:
    out = []
    for m in _data_list(payload, "openrouter"):
        mid = str(m.get("id", ""))
        if not mid or (free_only and not mid.endswith(":free")):
            continue
        params = m.get("supported_parameters") or []
        out.append(
            ModelInfo(
                model_id=mid,
                context_length=m.get("context_length"),
                supports_tools="tools" in params,
                supports_logprobs="logprobs" in params,
                is_alias=mid.startswith("~"),
            )
        )
    return sorted(out, key=lambda x: x.model_id)


def parse_openrouter_key(payload: Any) -> ObservedLimits:
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        raise DiscoveryError("openrouter: unexpected /key response (no 'data' object)")
    daily = data.get("free_model_daily_requests") or {}
    return ObservedLimits(
        rpd=daily.get("limit"),
        remaining_requests_day=daily.get("remaining"),
        source="openrouter /api/v1/key free_model_daily_requests "
        "(shared by all :free models; RPM not reported)",
    )


def parse_gemini_models(payload: Any) -> list[ModelInfo]:
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        raise DiscoveryError("gemini: unexpected model-list shape (no 'models' list)")
    out = []
    for m in models:
        if not isinstance(m, dict) or "generateContent" not in (m.get("supportedGenerationMethods") or []):
            continue
        out.append(
            ModelInfo(
                model_id=str(m.get("name", "")).removeprefix("models/"),
                context_length=m.get("inputTokenLimit"),
                output_token_limit=m.get("outputTokenLimit"),
            )
        )
    return sorted(out, key=lambda x: x.model_id)


# ---------------------------------------------------------------------------------------------- fetching
async def _get_json(client: httpx.AsyncClient, url: str, provider: str, headers: dict[str, str]) -> Any:
    try:
        r = await client.get(url, headers=headers)
    except httpx.HTTPError as e:
        raise DiscoveryError(f"{provider}: {type(e).__name__}: {e}") from e
    if r.status_code != 200:
        # Never echo request headers (they hold the key); the body is the provider's error message.
        raise DiscoveryError(f"{provider}: GET {url} -> HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


async def list_models(provider: str, api_key: str | None, client: httpx.AsyncClient) -> list[ModelInfo]:
    if provider == "openrouter":
        return parse_openrouter_models(await _get_json(client, OPENROUTER_MODELS_URL, provider, {}))
    if not api_key:
        raise DiscoveryError(f"{provider}: API key not set")
    if provider == "groq":
        payload = await _get_json(client, GROQ_MODELS_URL, provider, {"Authorization": f"Bearer {api_key}"})
        return parse_groq_models(payload)
    if provider == "gemini":
        payload = await _get_json(client, GEMINI_MODELS_URL, provider, {"x-goog-api-key": api_key})
        return parse_gemini_models(payload)
    raise DiscoveryError(f"discovery not supported for provider {provider!r}")


async def openrouter_key_limits(api_key: str, client: httpx.AsyncClient) -> ObservedLimits:
    auth = {"Authorization": f"Bearer {api_key}"}
    payload = await _get_json(client, OPENROUTER_KEY_URL, "openrouter", auth)
    return parse_openrouter_key(payload)


async def discover(
    provider: str,
    *,
    api_key: str | None,
    client: httpx.AsyncClient,
    gateway: Any = None,
    probe_models: list[str] | None = None,
) -> DiscoveryReport:
    """List a provider's models and, for each model in ``probe_models``, read limits from one live request.

    Each probe costs one request of free quota and goes through the gateway (budget guard, rate limiter,
    ledger), so a model missing from ``configs/providers.yaml`` or not marked free is refused, not called.
    """
    if provider not in SUPPORTED_PROVIDERS:
        raise DiscoveryError(
            f"discovery not supported for provider {provider!r}; use one of {SUPPORTED_PROVIDERS}"
        )
    report = DiscoveryReport(provider=provider, models=await list_models(provider, api_key, client))
    if provider == "openrouter":
        if api_key:
            report.limits["*"] = await openrouter_key_limits(api_key, client)
        else:
            report.notes.append("OPENROUTER_API_KEY not set: public model list only, no key limits")
    if provider == "gemini":
        report.notes.append(
            "Google documents no rate-limit headers; read per-model RPM/RPD in AI Studio "
            "(aistudio.google.com/rate-limit). "
            "Probes record any rate-limit-like headers that do appear."
        )
    for model in probe_models or []:
        if gateway is None:
            raise DiscoveryError("probing limits needs a gateway")
        resp = await gateway.probe_limits(provider, model)
        if provider == "groq":
            report.limits[model] = parse_groq_rate_headers(resp.headers)
        else:
            norm = normalise_headers(resp.headers)
            seen = {k: v for k, v in norm.items() if "ratelimit" in k or "quota" in k}
            report.limits[model] = ObservedLimits(source=f"probe headers: {seen or 'none'}")
        report.notes.append(f"probe {provider}/{model}: answered by {resp.model_answered}")
    return report
