"""Per-model capability registry (``supports_logprobs`` and friends).

Why this module exists: G-Eval's probability-weighted score needs token logprobs, but provider
support is inconsistent and LiteLLM's model map has no logprob flag (notes §7; LiteLLM 1.113.5 even
drops logprobs for Ollama). A request that silently comes back without logprobs would corrupt judge
scores. So each model has an *explicit* ``supports_logprobs`` flag, set by an empirical probe (or by
config), and the gateway refuses logprob requests to models where it isn't ``True`` (ADR-0003 §5).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from argus.gateway.errors import CapabilityError
from argus.gateway.types import LLMRequest, LLMResponse

CapabilitySource = Literal["probe", "config", "default"]


class ModelCapabilities(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    supports_logprobs: bool | None = None  # None = unknown (never probed)
    max_top_logprobs: int | None = Field(default=None, ge=0)
    supports_n: bool | None = None
    source: CapabilitySource = "default"
    probed_at: AwareDatetime | None = None
    notes: str = ""


class CapabilityRegistry:
    """JSON-file-backed map ``"provider/model" -> ModelCapabilities``."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._caps: dict[str, ModelCapabilities] = {}
        if self.path is not None and self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._caps = {k: ModelCapabilities.model_validate(v) for k, v in raw.items()}

    def get(self, provider: str, model: str) -> ModelCapabilities:
        return self._caps.get(f"{provider}/{model}", ModelCapabilities())

    def set(self, provider: str, model: str, caps: ModelCapabilities) -> None:
        self._caps[f"{provider}/{model}"] = caps
        self.save()

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: v.model_dump(mode="json") for k, v in sorted(self._caps.items())}
        self.path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def check(self, req: LLMRequest) -> None:
        """Raise ``CapabilityError`` if the request needs something the model isn't known to support."""
        caps = self.get(req.provider, req.model)
        if req.logprobs and caps.supports_logprobs is not True:
            state = "unknown (never probed)" if caps.supports_logprobs is None else "not supported"
            raise CapabilityError(
                f"{req.target}: logprobs requested but support is {state}. "
                f"Run `argus gateway probe {req.provider} {req.model}` or use sampling mode."
            )
        if (
            req.top_logprobs is not None
            and caps.max_top_logprobs is not None
            and req.top_logprobs > caps.max_top_logprobs
        ):
            raise CapabilityError(
                f"{req.target}: top_logprobs={req.top_logprobs} > supported {caps.max_top_logprobs}"
            )
        if req.n > 1 and caps.supports_n is False:
            raise CapabilityError(f"{req.target}: n={req.n} not supported; send separate samples")


def capabilities_from_probe(response: LLMResponse, requested_top: int) -> ModelCapabilities:
    """Interpret a probe response: logprobs are supported only if they actually came back."""
    lps = response.choices[0].logprobs
    got = bool(lps)
    max_top = max((len(t.top_logprobs) for t in lps), default=0) if lps else None
    return ModelCapabilities(
        supports_logprobs=got,
        max_top_logprobs=(max_top if got and max_top else (0 if got else None)),
        source="probe",
        probed_at=datetime.now(UTC),
        notes=f"probe requested top_logprobs={requested_top}; model answered as {response.model_answered}",
    )
