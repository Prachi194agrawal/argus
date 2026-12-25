"""Request/response types for the LLM gateway.

Why this module exists: the cache key, the ledger, rate limiting and tracing all need one exact,
hashable description of "this LLM call". ``LLMRequest`` is that description; its ``cache_key()``
is the content hash of everything that can change the model's answer (ADR-0006 §3).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from argus.core.hashing import content_hash

Role = Literal["agent_backbone", "judge", "user_sim", "utility"]
# Fields that change routing or tracing but never the model's answer, so they stay out of the cache key.
TRACE_ONLY_FIELDS = {"role", "actor", "text_step_kind"}
TextStepKind = Literal["message", "thought", "plan", "handoff"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LLMRequest(_Model):
    """One chat-completion call. ``role`` decides rotation policy but not the cache key."""

    provider: str = Field(min_length=1)  # key in configs/providers.yaml, e.g. "groq", "ollama"
    model: str = Field(min_length=1)  # provider's model ID, e.g. "openai/gpt-oss-120b"
    messages: list[dict[str, JsonValue]] = Field(min_length=1)
    role: Role
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int = Field(default=512, gt=0)
    seed: int | None = None
    n: int = Field(default=1, ge=1, le=32)
    logprobs: bool = False
    top_logprobs: int | None = Field(default=None, ge=0, le=20)
    tools: list[dict[str, JsonValue]] | None = None
    response_format: dict[str, JsonValue] | None = None
    sample_index: int = Field(default=0, ge=0)  # makes repeated samples distinct cache entries
    extra: dict[str, JsonValue] = Field(default_factory=dict)
    # Trace hints (not sent to the provider, not part of the cache key). ``actor`` attributes the call's
    # output to e.g. ``user_sim``; ``text_step_kind`` records text output as e.g. a ``plan`` step instead
    # of a ``message`` (ADR-0009).
    actor: str | None = None
    text_step_kind: TextStepKind | None = None

    @model_validator(mode="after")
    def _logprob_args(self) -> LLMRequest:
        if self.top_logprobs is not None and not self.logprobs:
            raise ValueError("top_logprobs requires logprobs=True")
        return self

    def cache_key(self) -> str:
        return content_hash(self.model_dump(mode="json", exclude=TRACE_ONLY_FIELDS))

    @property
    def target(self) -> str:
        return f"{self.provider}/{self.model}"


class TopLogprob(_Model):
    token: str
    logprob: float


class TokenLogprob(_Model):
    token: str
    logprob: float
    top_logprobs: list[TopLogprob] = Field(default_factory=list)


class Choice(_Model):
    text: str | None = None
    tool_calls: list[dict[str, JsonValue]] = Field(default_factory=list)
    finish_reason: str | None = None
    logprobs: list[TokenLogprob] | None = None


class RawCompletion(_Model):
    """What a backend returns before the gateway adds cost, cache and ledger information."""

    choices: list[Choice] = Field(min_length=1)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    model_answered: str
    response_id: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)


class LLMResponse(_Model):
    request_key: str
    provider: str
    model_requested: str
    model_answered: str
    choices: list[Choice] = Field(min_length=1)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0  # actually charged (0 on free tiers)
    hypothetical_cost_usd: float | None = None  # list price, if known
    cached: bool = False
    latency_s: float = 0.0
    rotated_from: str | None = None  # set when a utility call was served by a fallback model
    response_id: str | None = None
    # Provider response headers (e.g. rate-limit info). Never cached: on a hit they would be stale.
    headers: dict[str, str] = Field(default_factory=dict)

    @property
    def text(self) -> str | None:
        return self.choices[0].text
