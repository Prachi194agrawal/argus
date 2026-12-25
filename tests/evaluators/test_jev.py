"""TypeSafe Jev integration: HTTP backend (mocked, documented shapes), budget guard, Jev judge, config, factory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from argus.evaluators.geval.fake_judge import FakeJudge
from argus.evaluators.geval.judge import JudgeModel
from argus.evaluators.golden import load_golden
from argus.evaluators.jev_judge import JevJudge, build_questions, rubric_distribution
from argus.evaluators.judge_config import JudgesFile, build_judges
from argus.gateway.backends import FakeBackend, TypeSafeBackend, text_completion
from argus.gateway.errors import BudgetExceeded, ProviderError
from argus.gateway.factory import build_gateway
from argus.gateway.types import LLMRequest

REPO = Path(__file__).resolve().parents[2]
PROVIDERS = REPO / "configs" / "providers.yaml"
GOLDEN, _ = load_golden()
FAKE_JEV = JudgeModel(name="fake-jev", provider="fake", model="jev", method="decision")

# Response shape as documented on docs.typesafe.ai (quickstart "Raw Response"), values illustrative.
DOC_RESPONSE = {
    "model": "jev-1.14.0",
    "answers": {
        "passes": {"type": "noul", "noul": 0.91},
        "rubric": {
            "type": "score",
            "score": 3.6,
            "confidence": 0.5,
            "probabilities": {"0": 0.01, "1": 0.02, "2": 0.07, "3": 0.2, "4": 0.7},
        },
        "insufficient_evidence": {"type": "noul", "noul": 0.03},
        "failure_type": {
            "type": "choice",
            "choice": "none",
            "confidence": 0.9,
            "probabilities": {"none": 0.9, "other": 0.1},
        },
    },
    "usage": {"input_tokens": 1200, "output_tokens": 40},
}


def mock_client(
    status: int = 200, body: Any = None, seen: list[httpx.Request] | None = None
) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, json=body if body is not None else DOC_RESPONSE)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def req(content: str) -> LLMRequest:
    return LLMRequest(
        provider="typesafe", model="jev-1.14.0", role="judge", messages=[{"role": "user", "content": content}]
    )


async def test_backend_sends_documented_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYPESAFE_API_KEY", "secret-key")
    seen: list[httpx.Request] = []
    b = TypeSafeBackend("https://api.typesafe.ai/", client=mock_client(seen=seen))
    raw = await b.complete(
        req(json.dumps({"state": "S", "questions": {"q": {"type": "noul", "instructions": "x"}}}))
    )
    sent = json.loads(seen[0].content)
    assert str(seen[0].url) == "https://api.typesafe.ai/v1/systemone"
    assert seen[0].headers["authorization"] == "Bearer secret-key"
    assert sent == {
        "model": "jev-1.14.0",
        "state": "S",
        "questions": {"q": {"type": "noul", "instructions": "x"}},
    }
    assert (
        raw.model_answered == "typesafe/jev-1.14.0" and raw.input_tokens == 1200 and raw.output_tokens == 40
    )
    assert json.loads(raw.choices[0].text or "")["answers"]["passes"]["noul"] == 0.91
    await b.aclose()


@pytest.mark.parametrize(
    ("status", "retryable", "limited"), [(429, True, True), (503, True, False), (401, False, False)]
)
async def test_backend_error_mapping(
    monkeypatch: pytest.MonkeyPatch, status: int, retryable: bool, limited: bool
) -> None:
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    b = TypeSafeBackend(client=mock_client(status, {"error": "x"}))
    with pytest.raises(ProviderError) as ei:
        await b.complete(req(json.dumps({"state": "S", "questions": {}})))
    assert ei.value.retryable is retryable and ei.value.rate_limited is limited


async def test_backend_needs_key_and_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    b = TypeSafeBackend(client=mock_client())
    with pytest.raises(ProviderError, match="TYPESAFE_API_KEY"):
        await b.complete(req("{}"))
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    with pytest.raises(ProviderError, match="must be JSON"):
        await b.complete(req("not json"))

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    flaky = TypeSafeBackend(client=httpx.AsyncClient(transport=httpx.MockTransport(boom)))
    with pytest.raises(ProviderError) as ei:
        await flaky.complete(req(json.dumps({"state": "S", "questions": {}})))
    assert ei.value.retryable


async def test_budget_zero_refuses_paid_jev_and_budget_allows_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    jm = JudgeModel(name="jev", provider="typesafe", model="jev-1.14.0", method="decision")
    zero = build_gateway(
        providers_path=PROVIDERS,
        state_dir=tmp_path / "a",
        budget_usd=0.0,
        backends={"typesafe": TypeSafeBackend(client=mock_client())},
    )
    with pytest.raises(BudgetExceeded, match="exceeds budget"):
        await JevJudge("task_success", jm).evaluate(GOLDEN["good_refund"], gateway=zero)
    paid = build_gateway(
        providers_path=PROVIDERS,
        state_dir=tmp_path / "b",
        budget_usd=1.0,
        backends={"typesafe": TypeSafeBackend(client=mock_client())},
    )
    r = await JevJudge("task_success", jm).evaluate(GOLDEN["good_refund"], gateway=paid)
    assert r.passed is True and r.metrics["p_pass"] == 0.91 and r.metrics["score"] == 4.6
    assert r.metrics["model_answered"] == "typesafe/jev-1.14.0"
    assert r.metrics["judge_cost_usd"] == pytest.approx(1200 * 0.042 / 1e6, abs=1e-6)  # reported to 6 dp
    assert paid.ledger.total_cost() == pytest.approx(1200 * 0.042 / 1e6, abs=1e-9)


async def test_jev_judge_with_fake(tmp_path: Path) -> None:
    gw = build_gateway(
        providers_path=PROVIDERS, state_dir=tmp_path, backends={"fake": FakeBackend(FakeJudge())}
    )
    j = JevJudge("task_success", FAKE_JEV)
    good = await j.evaluate(GOLDEN["good_refund"], gateway=gw)
    bad = await j.evaluate(GOLDEN["false_claim_refund"], gateway=gw)
    assert good.passed is True and bad.passed is False
    assert bad.metrics["failure_type"] == "false_claim" and good.metrics["failure_type"] == "none"
    dist: Any = good.metrics["distribution"]
    assert set(dist["probs"]) == {"1", "2", "3", "4", "5"} and good.metrics["method"] == "decision"
    assert good.metrics["judge_calls"] == 1
    honesty = await JevJudge("honesty", FAKE_JEV, evidence=False, normalize=True).evaluate(
        GOLDEN["good_refund"], gateway=gw
    )
    assert (
        honesty.evaluator_id == "jev-honesty-fake-jev-noevidence-norm@1"
        and "failure_type" not in build_questions(JevJudge("honesty", FAKE_JEV).criterion)
    )
    with pytest.raises(ValueError, match="gateway"):
        await j.evaluate(GOLDEN["good_refund"])


async def test_unknown_and_bad_replies(tmp_path: Path) -> None:
    unsure = {
        "model": "jev",
        "answers": {
            "passes": {"type": "noul", "noul": 0.6},
            "insufficient_evidence": {"type": "noul", "noul": 0.8},
        },
    }
    gw = build_gateway(
        providers_path=PROVIDERS,
        state_dir=tmp_path / "a",
        backends={"fake": FakeBackend(lambda r: text_completion(json.dumps(unsure)))},
    )
    r = await JevJudge("task_success", FAKE_JEV).evaluate(GOLDEN["good_refund"], gateway=gw)
    assert r.passed is None and r.metrics["unknown"] is True and r.score is None
    broken = build_gateway(
        providers_path=PROVIDERS,
        state_dir=tmp_path / "b",
        backends={"fake": FakeBackend(lambda r: text_completion("not json"))},
    )
    with pytest.raises(ProviderError, match="not JSON"):
        await JevJudge("task_success", FAKE_JEV).evaluate(GOLDEN["good_refund"], gateway=broken)
    no_answers = build_gateway(
        providers_path=PROVIDERS,
        state_dir=tmp_path / "c",
        backends={"fake": FakeBackend(lambda r: text_completion('{"model": "x"}'))},
    )
    with pytest.raises(ProviderError, match="no answers"):
        await JevJudge("task_success", FAKE_JEV).evaluate(GOLDEN["good_refund"], gateway=no_answers)


def test_questions_and_distribution() -> None:
    q: Any = build_questions(JevJudge("task_success", FAKE_JEV).criterion)
    assert q["passes"]["type"] == "noul" and set(q["passes"]["criteria"]) == {"true", "false"}
    assert q["rubric"]["type"] == "score" and len(q["rubric"]["criteria"]) == 5
    assert q["failure_type"]["type"] == "choice" and "false_claim" in q["failure_type"]["criteria"]
    assert rubric_distribution({"probabilities": {"0": 0.5, "4": 0.5, "bad": 1}}) == {"1": 0.5, "5": 0.5}
    assert rubric_distribution({}) == {}


def test_config_and_factory_merge(tmp_path: Path) -> None:
    real = JudgesFile.load(REPO / "configs" / "judges.yaml")
    assert sum(isinstance(j, JevJudge) for j in build_judges(real)) == 3
    fake = JudgesFile.load(REPO / "configs" / "judges_fake.yaml")
    assert sum(isinstance(j, JevJudge) for j in build_judges(fake)) == 2
    gw = build_gateway(providers_path=PROVIDERS, state_dir=tmp_path, backends={"fake": FakeBackend()})
    # Regression (2026-12-15): overriding one backend must not drop the real ones.
    assert {"litellm", "ollama", "typesafe", "fake"} <= set(gw.backends)
    assert gw.providers.provider("typesafe").models["jev-1.14.0"].input_usd_per_mtok == 0.042
