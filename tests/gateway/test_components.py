"""Gateway building blocks: request types, cache, ledger/budget, providers config, capabilities, factory."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from argus.gateway.cache import ResponseCache
from argus.gateway.capabilities import CapabilityRegistry, ModelCapabilities, capabilities_from_probe
from argus.gateway.errors import BudgetExceeded, CapabilityError
from argus.gateway.factory import budget_from_env, build_gateway, load_dotenv
from argus.gateway.ledger import BudgetGuard, Ledger, LedgerEntry
from argus.gateway.providers import ProvidersConfig
from argus.gateway.types import Choice, LLMResponse, TokenLogprob, TopLogprob
from tests.conftest import fake_providers, req

REPO = Path(__file__).resolve().parents[2]


def resp(**kw: object) -> LLMResponse:
    base: dict[str, object] = {
        "request_key": "k",
        "provider": "fake",
        "model_requested": "m",
        "model_answered": "fake/m",
        "choices": [Choice(text="hi")],
        "cost_usd": 0.5,
    }
    base.update(kw)
    return LLMResponse(**base)


# ------------------------------------------------------------------------------------ types
def test_cache_key_rules() -> None:
    assert req(role="judge").cache_key() == req(role="utility").cache_key()
    assert req(sample_index=1).cache_key() != req(sample_index=0).cache_key()
    assert req(temperature=0.0).cache_key() != req(temperature=1.0).cache_key()
    assert req().target == "fake/m"
    with pytest.raises(ValidationError, match="top_logprobs requires"):
        req(top_logprobs=3)


# ------------------------------------------------------------------------------------ cache
def test_cache_roundtrip(tmp_path: Path) -> None:
    c = ResponseCache(tmp_path / "c.sqlite")
    assert c.get("k") is None
    c.put("k", resp())
    c.put("k", resp(choices=[Choice(text="different")]))  # first write wins
    hit = c.get("k")
    assert hit is not None and hit.cached and hit.cost_usd == 0.0 and hit.text == "hi"
    assert len(c) == 1
    c.close()


# ------------------------------------------------------------------------------------ ledger + budget
def test_ledger_and_budget(tmp_path: Path) -> None:
    led = Ledger(tmp_path / "l.sqlite")
    led.record(
        LedgerEntry(
            ts=1.0,
            request_key="a",
            role="judge",
            provider="groq",
            model_requested="x",
            status="ok",
            input_tokens=10,
            output_tokens=2,
            cost_usd=0.25,
            hypothetical_cost_usd=0.3,
        )
    )
    led.record(
        LedgerEntry(
            ts=2.0, request_key="a", role="judge", provider="groq", model_requested="x", status="cache_hit"
        )
    )
    assert led.total_cost() == pytest.approx(0.25)
    assert [e.status for e in led.entries()] == ["ok", "cache_hit"]
    summary = {(r["status"]): r for r in led.summary()}
    assert summary["ok"]["calls"] == 1 and summary["ok"]["hypothetical_cost_usd"] == pytest.approx(0.3)

    guard = BudgetGuard(0.3, led)
    guard.check("x", 0.05)
    with pytest.raises(BudgetExceeded):
        guard.check("x", 0.06)
    with pytest.raises(BudgetExceeded, match="fail closed"):
        guard.check("x", None)
    with pytest.raises(ValueError):
        BudgetGuard(-1, led)
    led.close()


# ------------------------------------------------------------------------------------ providers
def test_repo_providers_yaml_loads_and_is_safe() -> None:
    cfg = ProvidersConfig.from_yaml(REPO / "configs" / "providers.yaml")
    assert set(cfg.providers) >= {"gemini", "groq", "openrouter", "ollama"}
    assert cfg.is_free("ollama", "any-local-model")  # free_by_default
    assert cfg.worst_case_cost("groq", "unlisted-model", 1000, 1000) is None  # unknown -> fail closed
    assert cfg.providers["openrouter"].shared_limits is not None
    assert cfg.rotation_targets("agent_backbone") == [] and cfg.rotation_targets("judge") == []
    assert cfg.provider("groq").day_reset_tz == "UTC"


def test_provider_costs_and_unknown_provider() -> None:
    cfg = fake_providers()
    assert cfg.worst_case_cost("fake", "m", 10, 10) == 0.0
    assert cfg.worst_case_cost("fake", "paid", 1_000_000, 500_000) == pytest.approx(2.0)
    assert cfg.worst_case_cost("fake", "noprice", 1, 1) is None
    assert [t.model for t in cfg.rotation_targets("utility")] == ["backup"]
    with pytest.raises(KeyError, match="unknown provider"):
        cfg.provider("nope")


# ------------------------------------------------------------------------------------ capabilities
def test_capability_registry(tmp_path: Path) -> None:
    reg = CapabilityRegistry(tmp_path / "caps.json")
    with pytest.raises(CapabilityError, match="unknown"):
        reg.check(req(logprobs=True))
    reg.set("fake", "m", ModelCapabilities(supports_logprobs=False, source="config"))
    with pytest.raises(CapabilityError, match="not supported"):
        reg.check(req(logprobs=True))
    reg.set("fake", "m", ModelCapabilities(supports_logprobs=True, max_top_logprobs=5, supports_n=False))
    reg.check(req(logprobs=True, top_logprobs=5))
    with pytest.raises(CapabilityError, match="top_logprobs"):
        reg.check(req(logprobs=True, top_logprobs=6))
    with pytest.raises(CapabilityError, match="n=3"):
        reg.check(req(n=3))
    reloaded = CapabilityRegistry(tmp_path / "caps.json")
    assert reloaded.get("fake", "m").supports_logprobs is True
    CapabilityRegistry().set("a", "b", ModelCapabilities())  # in-memory registry: save is a no-op


def test_capabilities_from_probe() -> None:
    lp = [TokenLogprob(token="7", logprob=0.0, top_logprobs=[TopLogprob(token="7", logprob=0.0)] * 3)]
    yes = capabilities_from_probe(resp(choices=[Choice(text="7", logprobs=lp)]), 3)
    assert yes.supports_logprobs and yes.max_top_logprobs == 3
    no = capabilities_from_probe(resp(), 3)
    assert no.supports_logprobs is False and no.max_top_logprobs is None
    zero = capabilities_from_probe(
        resp(choices=[Choice(text="7", logprobs=[TokenLogprob(token="7", logprob=0.0)])]), 3
    )
    assert zero.supports_logprobs and zero.max_top_logprobs == 0


# ------------------------------------------------------------------------------------ factory
def test_load_dotenv_and_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = tmp_path / ".env"
    env.write_text("# comment\nexport ARGUS_T1='a b'\nARGUS_T2=\"x\"\nnot a pair\nARGUS_T3=keep\n")
    monkeypatch.setenv("ARGUS_T3", "existing")
    monkeypatch.delenv("ARGUS_T1", raising=False)
    monkeypatch.delenv("ARGUS_T2", raising=False)
    loaded = load_dotenv(env)
    assert loaded == {"ARGUS_T1": "a b", "ARGUS_T2": "x"} and os.environ["ARGUS_T3"] == "existing"
    assert load_dotenv(tmp_path / "missing.env") == {}
    monkeypatch.delenv("ARGUS_BUDGET_USD", raising=False)
    assert budget_from_env() == 0.0
    monkeypatch.setenv("ARGUS_BUDGET_USD", "1.5")
    assert budget_from_env() == 1.5


def test_build_gateway_from_repo_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARGUS_BUDGET_USD", "0")
    gw = build_gateway(providers_path=REPO / "configs" / "providers.yaml", state_dir=tmp_path)
    assert set(gw.backends) == {"litellm", "ollama", "typesafe", "fake"}
    assert gw.budget.budget_usd == 0.0
    assert (tmp_path / "cache.sqlite").exists() and (tmp_path / "ledger.sqlite").exists()
