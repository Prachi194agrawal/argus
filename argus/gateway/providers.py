"""Provider configuration: free-tier flags, prices, rate limits and rotation lists.

Why this module exists: with ``ARGUS_BUDGET_USD=0`` (ADR-0006) the gateway must know, for every
model, whether it is free, what its quotas are, and which fallbacks a ``utility`` call may rotate to.
Keeping this in ``configs/providers.yaml`` (not in code) means model IDs and limits can be corrected
from the user's real console without code changes. Unknown models are treated as *paid* (fail
closed), so a typo can't silently spend money.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from argus.gateway.types import Role

BackendName = Literal["litellm", "ollama", "typesafe", "fake"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Limits(_Model):
    """Request/token limits. ``None`` = no limit enforced for that window."""

    rpm: int | None = Field(default=None, gt=0)
    rpd: int | None = Field(default=None, gt=0)
    tpm: int | None = Field(default=None, gt=0)
    tpd: int | None = Field(default=None, gt=0)


class ModelEntry(_Model):
    free: bool = False
    input_usd_per_mtok: float | None = Field(default=None, ge=0)
    output_usd_per_mtok: float | None = Field(default=None, ge=0)
    limits: Limits = Field(default_factory=Limits)
    verified: bool = False  # True once ID and limits were confirmed with the user's own key
    notes: str = ""


class ProviderEntry(_Model):
    backend: BackendName
    otel_provider_name: str  # well-known gen_ai.provider.name value where one exists
    litellm_prefix: str | None = None  # LiteLLM model prefix, e.g. "gemini", "groq", "openrouter"
    api_key_env: str | None = None
    base_url_env: str | None = None
    base_url_default: str | None = None
    day_reset_tz: str = "UTC"  # time zone in which the provider's daily quota resets
    shared_limits: Limits | None = None  # limits shared by *all* models of this provider
    free_by_default: bool = False  # e.g. local Ollama: any model is free, no need to list it
    models: dict[str, ModelEntry] = Field(default_factory=dict)


class RotationTarget(_Model):
    provider: str
    model: str


class ProvidersConfig(_Model):
    providers: dict[str, ProviderEntry]
    # Only these roles may rotate on quota/429 (ADR-0006 §2). Backbone and judge never do.
    rotation: dict[Role, list[RotationTarget]] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ProvidersConfig:
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def provider(self, name: str) -> ProviderEntry:
        try:
            return self.providers[name]
        except KeyError:
            raise KeyError(f"unknown provider {name!r}; add it to configs/providers.yaml") from None

    def model_entry(self, provider: str, model: str) -> ModelEntry | None:
        entry = self.provider(provider)
        found = entry.models.get(model)
        if found is None and entry.free_by_default:
            return ModelEntry(free=True)
        return found

    def is_free(self, provider: str, model: str) -> bool:
        entry = self.model_entry(provider, model)
        return entry is not None and entry.free

    def worst_case_cost(
        self, provider: str, model: str, input_tokens: int, output_tokens: int
    ) -> float | None:
        """Upper-bound cost in USD, 0 for free models, ``None`` if the price is unknown."""
        entry = self.model_entry(provider, model)
        if entry is None:
            return None
        if entry.free:
            return 0.0
        if entry.input_usd_per_mtok is None or entry.output_usd_per_mtok is None:
            return None
        return (input_tokens * entry.input_usd_per_mtok + output_tokens * entry.output_usd_per_mtok) / 1e6

    def rotation_targets(self, role: Role) -> list[RotationTarget]:
        if role in ("agent_backbone", "judge"):
            return []  # never rotate the system under test or the measuring instrument
        return list(self.rotation.get(role, []))
