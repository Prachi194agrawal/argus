"""LLM gateway: one path for every LLM call (cache, budget, quotas, retries, logprobs, tracing).

Why this package exists: see ``argus/gateway/client.py`` and ADR-0003 / ADR-0006.
"""

from argus.gateway.backends import FakeBackend, LiteLLMBackend, OllamaBackend, text_completion
from argus.gateway.cache import ResponseCache
from argus.gateway.capabilities import CapabilityRegistry, ModelCapabilities
from argus.gateway.client import Gateway
from argus.gateway.errors import (
    BudgetExceeded,
    CacheMiss,
    CapabilityError,
    ForbiddenRole,
    GatewayError,
    ProviderError,
    QuotaExhausted,
)
from argus.gateway.ledger import BudgetGuard, Ledger
from argus.gateway.providers import Limits, ProvidersConfig
from argus.gateway.ratelimit import RateLimiter, Scope
from argus.gateway.types import Choice, LLMRequest, LLMResponse, RawCompletion, TokenLogprob, TopLogprob

__all__ = [
    "BudgetExceeded",
    "BudgetGuard",
    "CacheMiss",
    "CapabilityError",
    "CapabilityRegistry",
    "Choice",
    "FakeBackend",
    "ForbiddenRole",
    "Gateway",
    "GatewayError",
    "LLMRequest",
    "LLMResponse",
    "Ledger",
    "Limits",
    "LiteLLMBackend",
    "ModelCapabilities",
    "OllamaBackend",
    "ProviderError",
    "ProvidersConfig",
    "QuotaExhausted",
    "RateLimiter",
    "RawCompletion",
    "ResponseCache",
    "Scope",
    "TokenLogprob",
    "TopLogprob",
    "text_completion",
]
