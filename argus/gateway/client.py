"""The LLM gateway: the single path for every LLM call in Argus.

Why this module exists (prompt §0.6, ADR-0003, ADR-0006): caching, budget enforcement, free-tier
quotas, retries, capability checks, cost accounting and tracing must apply to *every* call the same
way, or results stop being reproducible and spend stops being auditable. Agents, judges and the
simulated user only ever call ``Gateway.complete``.

Order of operations for one request::

    forbidden role? -> capability check -> cache lookup -> (offline? CacheMiss)
    -> budget guard -> rate limiter -> backend call (retry with backoff) -> ledger + cache + span

Rotation (ADR-0006 §2): only ``utility`` (and ``user_sim`` if configured) calls may fall back to
another model on quota/429. ``agent_backbone`` and ``judge`` calls never switch model, because that
would change the system under test or the measuring instrument.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, Status, StatusCode, Tracer
from pydantic import JsonValue

from argus.gateway.backends import Backend, hypothetical_cost, litellm_model_name
from argus.gateway.cache import ResponseCache
from argus.gateway.capabilities import CapabilityRegistry, ModelCapabilities, capabilities_from_probe
from argus.gateway.errors import CacheMiss, ForbiddenRole, ProviderError, QuotaExhausted
from argus.gateway.ledger import BudgetGuard, Ledger, LedgerEntry
from argus.gateway.providers import ProvidersConfig
from argus.gateway.ratelimit import RateLimiter, Scope
from argus.gateway.types import LLMRequest, LLMResponse, Role
from argus.tracing import semconv as sc
from argus.tracing.messages import to_semconv_input, to_semconv_output


def estimate_input_tokens(req: LLMRequest) -> int:
    """Conservative token estimate (~3 chars/token) without downloading a tokenizer."""
    chars = len(json.dumps(req.messages, ensure_ascii=False))
    if req.tools:
        chars += len(json.dumps(req.tools, ensure_ascii=False))
    return chars // 3 + 1


class Gateway:
    def __init__(
        self,
        *,
        providers: ProvidersConfig,
        backends: Mapping[str, Backend],
        cache: ResponseCache,
        ledger: Ledger,
        limiter: RateLimiter,
        capabilities: CapabilityRegistry,
        budget_usd: float = 0.0,
        offline: bool = False,
        forbidden_roles: frozenset[Role] = frozenset(),
        max_attempts: int = 5,
        base_delay_s: float = 1.0,
        max_delay_s: float = 60.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
        tracer: Tracer | None = None,
        capture_content: bool = True,
        run_id: str | None = None,
    ) -> None:
        self.providers = providers
        self.backends = dict(backends)
        self.cache = cache
        self.ledger = ledger
        self.limiter = limiter
        self.capabilities = capabilities
        self.budget = BudgetGuard(budget_usd, ledger)
        self.offline = offline
        self.forbidden_roles = forbidden_roles
        self.max_attempts = max_attempts
        self.base_delay_s = base_delay_s
        self.max_delay_s = max_delay_s
        self._sleep = sleep
        self._rng = rng or random.Random(0)
        self._tracer = tracer or trace.get_tracer("argus.gateway")
        self.capture_content = capture_content
        self.run_id = run_id

    # ------------------------------------------------------------------ public API
    async def complete(self, req: LLMRequest) -> LLMResponse:
        """Complete one request under all gateway policies."""
        if req.role in self.forbidden_roles:
            raise ForbiddenRole(f"role {req.role!r} is not allowed here (e.g. no agent calls during replay)")
        candidates = [req] + [
            req.model_copy(update={"provider": t.provider, "model": t.model})
            for t in self.providers.rotation_targets(req.role)
        ]
        for i, cand in enumerate(candidates):
            try:
                return await self._complete_one(cand, rotated_from=req.target if i > 0 else None)
            except (QuotaExhausted, ProviderError) as e:
                rotatable = isinstance(e, QuotaExhausted) or e.rate_limited
                if rotatable and i < len(candidates) - 1:
                    continue
                raise
        raise AssertionError("unreachable")  # pragma: no cover

    async def probe_capabilities(self, provider: str, model: str, top_logprobs: int = 5) -> ModelCapabilities:
        """Send one tiny request with logprobs on and record whether they actually come back."""
        req = LLMRequest(
            provider=provider,
            model=model,
            role="utility",
            max_tokens=5,
            temperature=0.0,
            logprobs=True,
            top_logprobs=top_logprobs,
            messages=[{"role": "user", "content": "Reply with the single digit 7."}],
        )
        try:
            resp = await self._complete_one(req, check_capabilities=False)
        except ProviderError as e:
            if e.retryable:
                raise
            caps = ModelCapabilities(supports_logprobs=False, source="probe", notes=f"probe rejected: {e}")
        else:
            caps = capabilities_from_probe(resp, top_logprobs)
        self.capabilities.set(provider, model, caps)
        return caps

    async def decide(
        self,
        provider: str,
        model: str,
        state: JsonValue,
        questions: dict[str, JsonValue],
        *,
        role: Role = "judge",
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Ask a structured decision model (TypeSafe Jev) typed questions about ``state``.

        Goes through ``complete`` (so cache, budget, quotas, ledger and tracing apply); returns the parsed
        ``answers`` dict and the raw response (which carries the answering model version and token usage).
        """
        body = json.dumps({"state": state, "questions": questions}, sort_keys=True, ensure_ascii=False)
        resp = await self.complete(
            LLMRequest(
                provider=provider,
                model=model,
                role=role,
                temperature=0.0,
                max_tokens=256,
                messages=[{"role": "user", "content": body}],
            )
        )
        try:
            parsed = json.loads(resp.text or "{}")
        except json.JSONDecodeError as e:
            raise ProviderError(f"{provider}/{model}: decision reply is not JSON", retryable=False) from e
        answers = parsed.get("answers") if isinstance(parsed, dict) else None
        if not isinstance(answers, dict):
            raise ProviderError(f"{provider}/{model}: decision reply has no answers", retryable=False)
        return answers, resp

    async def probe_limits(self, provider: str, model: str) -> LLMResponse:
        """Send one tiny live request (bypassing the cache) so the caller can read rate-limit headers.

        It still goes through the budget guard, the rate limiter and the ledger, like any other call.
        """
        req = LLMRequest(
            provider=provider,
            model=model,
            role="utility",
            max_tokens=8,
            temperature=0.0,
            messages=[{"role": "user", "content": "Reply with the single digit 7."}],
        )
        return await self._complete_one(req, check_capabilities=False, use_cache=False)

    # ------------------------------------------------------------------ internals
    def _scopes(self, req: LLMRequest) -> list[Scope]:
        entry = self.providers.provider(req.provider)
        scopes = []
        model_entry = entry.models.get(req.model)
        if model_entry is not None:
            scopes.append(Scope(req.target, model_entry.limits, entry.day_reset_tz))
        if entry.shared_limits is not None:
            scopes.append(Scope(f"{req.provider}/*", entry.shared_limits, entry.day_reset_tz))
        return scopes

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return retry_after
        return float(min(self.max_delay_s, self.base_delay_s * 2**attempt) * (0.5 + self._rng.random()))

    def _record(
        self,
        req: LLMRequest,
        status: str,
        *,
        resp: LLMResponse | None = None,
        attempt: int = 0,
        error: str | None = None,
        latency_s: float = 0.0,
        rotated_from: str | None = None,
    ) -> None:
        self.ledger.record(
            LedgerEntry(
                ts=time.time(),
                request_key=req.cache_key(),
                role=req.role,
                provider=req.provider,
                model_requested=req.model,
                model_answered=resp.model_answered if resp else None,
                status=status,
                input_tokens=resp.input_tokens if resp else 0,
                output_tokens=resp.output_tokens if resp else 0,
                cost_usd=resp.cost_usd if resp else 0.0,
                hypothetical_cost_usd=resp.hypothetical_cost_usd if resp else None,
                latency_s=latency_s,
                attempt=attempt,
                error=error,
                rotated_from=rotated_from,
                run_id=self.run_id,
            )
        )

    @contextmanager
    def _span(self, req: LLMRequest) -> Iterator[Span]:
        attrs: dict[str, Any] = {
            sc.GEN_AI_OPERATION_NAME: sc.OP_CHAT,
            sc.GEN_AI_PROVIDER_NAME: sc.provider_name(req.provider),
            sc.GEN_AI_REQUEST_MODEL: req.model,
            sc.GEN_AI_REQUEST_MAX_TOKENS: req.max_tokens,
            sc.ARGUS_ROLE: req.role,
            sc.ARGUS_REQUEST_KEY: req.cache_key(),
        }
        if req.temperature is not None:
            attrs[sc.GEN_AI_REQUEST_TEMPERATURE] = req.temperature
        if req.seed is not None:
            attrs[sc.GEN_AI_REQUEST_SEED] = req.seed
        if req.n > 1:
            attrs[sc.GEN_AI_REQUEST_CHOICE_COUNT] = req.n
        if self.run_id:
            attrs[sc.ARGUS_RUN_ID] = self.run_id
        if req.actor is not None:
            attrs[sc.ARGUS_ACTOR] = req.actor
        if req.text_step_kind is not None:
            attrs[sc.ARGUS_STEP_KIND] = req.text_step_kind
        if self.capture_content:
            attrs[sc.GEN_AI_INPUT_MESSAGES] = json.dumps(to_semconv_input(req.messages), ensure_ascii=False)
        with self._tracer.start_as_current_span(
            f"{sc.OP_CHAT} {req.model}",
            kind=SpanKind.CLIENT,
            attributes=attrs,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            yield span

    def _annotate(self, span: Span, resp: LLMResponse) -> None:
        span.set_attribute(sc.GEN_AI_RESPONSE_MODEL, resp.model_answered)
        span.set_attribute(sc.GEN_AI_USAGE_INPUT_TOKENS, resp.input_tokens)
        span.set_attribute(sc.GEN_AI_USAGE_OUTPUT_TOKENS, resp.output_tokens)
        span.set_attribute(sc.GEN_AI_RESPONSE_FINISH_REASONS, [c.finish_reason or "" for c in resp.choices])
        if resp.response_id:
            span.set_attribute(sc.GEN_AI_RESPONSE_ID, resp.response_id)
        span.set_attribute(sc.ARGUS_CACHE_HIT, resp.cached)
        span.set_attribute(sc.ARGUS_COST_USD, resp.cost_usd)
        if resp.hypothetical_cost_usd is not None:
            span.set_attribute(sc.ARGUS_HYPOTHETICAL_COST_USD, resp.hypothetical_cost_usd)
        if resp.rotated_from is not None:
            span.set_attribute(sc.ARGUS_ROTATED_FROM, resp.rotated_from)
        if self.capture_content:
            out = [to_semconv_output(c.text, c.tool_calls, c.finish_reason) for c in resp.choices]
            span.set_attribute(sc.GEN_AI_OUTPUT_MESSAGES, json.dumps(out, ensure_ascii=False))

    def _costs(self, req: LLMRequest, input_tokens: int, output_tokens: int) -> tuple[float, float | None]:
        entry = self.providers.provider(req.provider)
        hypo = None
        if entry.backend == "litellm":
            hypo = hypothetical_cost(
                litellm_model_name(entry.litellm_prefix, req.model), input_tokens, output_tokens
            )
        if self.providers.is_free(req.provider, req.model):
            return 0.0, hypo
        priced = self.providers.worst_case_cost(req.provider, req.model, input_tokens, output_tokens)
        return (priced if priced is not None else (hypo or 0.0)), hypo

    async def _complete_one(
        self,
        req: LLMRequest,
        *,
        check_capabilities: bool = True,
        rotated_from: str | None = None,
        use_cache: bool = True,
    ) -> LLMResponse:
        if check_capabilities:
            self.capabilities.check(req)
        key = req.cache_key()
        hit = self.cache.get(key) if use_cache else None
        if hit is not None:
            if rotated_from is not None:
                hit = hit.model_copy(update={"rotated_from": rotated_from})
            with self._span(req) as span:
                self._annotate(span, hit)
            self._record(req, "cache_hit", resp=hit, rotated_from=rotated_from)
            return hit
        if self.offline:
            raise CacheMiss(f"{req.target}: not in cache and gateway is offline")

        entry = self.providers.provider(req.provider)
        backend = self.backends.get(entry.backend)
        if backend is None:
            raise KeyError(f"no backend registered for {entry.backend!r}")
        est_in = estimate_input_tokens(req)
        est_out = req.max_tokens * req.n
        self.budget.check(
            req.target, self.providers.worst_case_cost(req.provider, req.model, est_in, est_out)
        )
        scopes = self._scopes(req)

        for attempt in range(self.max_attempts):
            reservation = await self.limiter.acquire(scopes, est_in + est_out)
            t0 = time.perf_counter()
            delay: float | None = None
            with self._span(req) as span:
                try:
                    raw = await backend.complete(req)
                except ProviderError as e:
                    latency = time.perf_counter() - t0
                    self.limiter.settle(reservation, 0)  # the request still counts toward RPM/RPD
                    self._record(req, "error", attempt=attempt, error=str(e)[:500], latency_s=latency)
                    span.set_attribute(sc.ERROR_TYPE, str(e.status or type(e).__name__))
                    span.set_status(Status(StatusCode.ERROR, str(e)[:200]))
                    if not e.retryable or attempt == self.max_attempts - 1:
                        raise
                    delay = self._backoff(attempt, e.retry_after)
                    if delay > self.max_delay_s:
                        raise QuotaExhausted(
                            f"{req.target}: provider asks to retry after {delay:.0f}s",
                            target=req.target,
                            window="retry-after",
                            retry_at=time.time() + delay,
                        ) from e
                else:
                    latency = time.perf_counter() - t0
                    self.limiter.settle(reservation, raw.input_tokens + raw.output_tokens)
                    cost, hypo = self._costs(req, raw.input_tokens, raw.output_tokens)
                    resp = LLMResponse(
                        request_key=key,
                        provider=req.provider,
                        model_requested=req.model,
                        model_answered=raw.model_answered,
                        choices=raw.choices,
                        input_tokens=raw.input_tokens,
                        output_tokens=raw.output_tokens,
                        cost_usd=cost,
                        hypothetical_cost_usd=hypo,
                        cached=False,
                        latency_s=latency,
                        response_id=raw.response_id,
                        headers=raw.headers,
                    )
                    if use_cache:
                        self.cache.put(key, resp)
                    if rotated_from is not None:
                        resp = resp.model_copy(update={"rotated_from": rotated_from})
                    self._annotate(span, resp)
                    self._record(
                        req, "ok", resp=resp, attempt=attempt, latency_s=latency, rotated_from=rotated_from
                    )
                    return resp
            assert delay is not None
            await self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover
