"""Build a ``Gateway`` from ``configs/providers.yaml`` and the environment.

Why this module exists: agents, judges, the demo and the CLI all need the same gateway wiring
(state directory, budget from ``ARGUS_BUDGET_USD``, API keys from ``.env``). One factory keeps that
wiring identical everywhere, and keeps secrets out of code: keys are only read from the environment.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from opentelemetry.trace import Tracer

from argus.gateway.backends import Backend, FakeBackend, LiteLLMBackend, OllamaBackend, TypeSafeBackend
from argus.gateway.cache import ResponseCache
from argus.gateway.capabilities import CapabilityRegistry
from argus.gateway.client import Gateway
from argus.gateway.ledger import Ledger
from argus.gateway.providers import ProvidersConfig
from argus.gateway.ratelimit import RateLimiter
from argus.gateway.types import Role

DEFAULT_STATE_DIR = Path(".argus_cache")
DEFAULT_PROVIDERS = Path("configs/providers.yaml")


def load_dotenv(path: str | Path = ".env", *, override: bool = False) -> dict[str, str]:
    """Minimal ``.env`` reader (KEY=VALUE lines, ``#`` comments). Returns what it loaded."""
    p = Path(path)
    loaded: dict[str, str] = {}
    if not p.exists():
        return loaded
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip().removeprefix("export ").strip(), value.strip().strip("'\"")
        if override or key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def budget_from_env(default: float = 0.0) -> float:
    raw = os.environ.get("ARGUS_BUDGET_USD")
    return float(raw) if raw else default


def _base_url(providers: ProvidersConfig, name: str, env: str, default: str) -> str:
    entry = providers.providers.get(name)
    env_name = entry.base_url_env if entry and entry.base_url_env else env
    return os.environ.get(env_name) or (
        entry.base_url_default if entry and entry.base_url_default else default
    )


def build_gateway(
    *,
    providers_path: str | Path = DEFAULT_PROVIDERS,
    state_dir: str | Path = DEFAULT_STATE_DIR,
    budget_usd: float | None = None,
    backends: Mapping[str, Backend] | None = None,
    offline: bool = False,
    forbidden_roles: frozenset[Role] = frozenset(),
    tracer: Tracer | None = None,
    run_id: str | None = None,
) -> Gateway:
    providers = ProvidersConfig.from_yaml(providers_path)
    state = Path(state_dir)
    prefixes = {name: p.litellm_prefix for name, p in providers.providers.items() if p.backend == "litellm"}
    defaults: dict[str, Backend] = {
        "litellm": LiteLLMBackend(prefixes),
        "ollama": OllamaBackend(_base_url(providers, "ollama", "OLLAMA_BASE_URL", "http://localhost:11434")),
        "typesafe": TypeSafeBackend(
            _base_url(providers, "typesafe", "TYPESAFE_BASE_URL", "https://api.typesafe.ai")
        ),
        "fake": FakeBackend(),
    }
    # Caller overrides (e.g. a scripted fake for tests) are *added* to the real backends, never replace them:
    # replacing them made real providers unreachable in `argus run` / `argus judge` (bug found 2026-12-15).
    backends = {**defaults, **(backends or {})}
    return Gateway(
        providers=providers,
        backends=backends,
        cache=ResponseCache(state / "cache.sqlite"),
        ledger=Ledger(state / "ledger.sqlite"),
        limiter=RateLimiter(state / "ratelimit.sqlite"),
        capabilities=CapabilityRegistry(state / "capabilities.json"),
        budget_usd=budget_from_env() if budget_usd is None else budget_usd,
        offline=offline,
        forbidden_roles=forbidden_roles,
        tracer=tracer,
        run_id=run_id,
    )
