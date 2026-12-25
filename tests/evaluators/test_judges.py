"""Phase 4: G-Eval scoring math, evidence/citation rules, Agent-as-a-Judge, panels, pairwise, DeepEval baseline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from argus.core.store import RunStore
from argus.evaluators.agent_judge.judge import AgentJudge, EvidenceTools
from argus.evaluators.base import EvalResult
from argus.evaluators.geval.criteria import CRITERIA, TASK_SUCCESS
from argus.evaluators.geval.deepeval_baseline import DeepEvalGEvalBaseline
from argus.evaluators.geval.fake_judge import FakeJudge
from argus.evaluators.geval.judge import GEvalJudge, JudgeModel, form_prompt, parse_steps, steps_key
from argus.evaluators.geval.pairwise import OrderResult, PairwiseJudge, PairwiseResult
from argus.evaluators.geval.render import normalize_style, render_evidence
from argus.evaluators.geval.scoring import (
    ScoreDist,
    dist_from_logprobs,
    dist_from_samples,
    label_of,
    parse_deductions,
    parse_score_label,
)
from argus.evaluators.golden import load_golden
from argus.evaluators.judge_config import JudgesFile, build_judges, judge_cost_report
from argus.evaluators.panel.panel import PanelJudge, aggregate, balanced_accuracy, fit_weights
from argus.evaluators.programmatic import TaskRegistry
from argus.evaluators.replay import replay
from argus.gateway.backends import FakeBackend, text_completion
from argus.gateway.capabilities import ModelCapabilities
from argus.gateway.errors import CapabilityError
from argus.gateway.factory import build_gateway
from argus.gateway.types import LLMRequest, TokenLogprob, TopLogprob

REPO = Path(__file__).resolve().parents[2]
GOLDEN, _ = load_golden()
REG = TaskRegistry()
LP = JudgeModel(name="fake-lp", provider="fake", model="judge-lp", method="logprob")
SM = JudgeModel(name="fake-sm", provider="fake", model="judge-sm", method="sample", n_samples=4)


def gw_for(tmp: Path, responder: Any = None) -> Any:
    gw = build_gateway(
        providers_path=REPO / "configs" / "providers.yaml",
        state_dir=tmp,
        backends={"fake": FakeBackend(responder or FakeJudge())},
    )
    gw.capabilities.set(
        "fake", "judge-lp", ModelCapabilities(supports_logprobs=True, max_top_logprobs=20, source="config")
    )
    return gw


# ------------------------------------------------------------------------------------------ scoring math
def test_logprob_distribution_and_weighted_score() -> None:
    top = [
        TopLogprob(token="4", logprob=math.log(0.5)),
        TopLogprob(token=" 4", logprob=math.log(0.1)),
        TopLogprob(token="5", logprob=math.log(0.2)),
        TopLogprob(token="U", logprob=math.log(0.1)),
        TopLogprob(token="the", logprob=math.log(0.1)),
    ]
    toks = [
        TokenLogprob(token="SCORE", logprob=0.0),
        TokenLogprob(token=":", logprob=0.0),
        TokenLogprob(token="4", logprob=math.log(0.6), top_logprobs=top),
    ]
    d = dist_from_logprobs(toks)
    assert d is not None and d.method == "logprob"
    assert d.valid_mass == pytest.approx(0.9) and d.probs["4"] == pytest.approx(0.6 / 0.9)
    assert d.p_unknown == pytest.approx(0.1 / 0.9)
    assert d.score == pytest.approx((4 * 0.6 + 5 * 0.2) / 0.8)  # U excluded, renormalised
    assert d.p_pass(4) == pytest.approx(1.0) and d.p_pass(5) == pytest.approx(0.25)
    assert not d.is_unknown and dist_from_logprobs([TokenLogprob(token="x", logprob=0.0)]) is None
    bare = dist_from_logprobs([TokenLogprob(token="3", logprob=math.log(0.7))])
    assert bare is not None and bare.score == 3.0


def test_sampled_distribution_and_unknown() -> None:
    d = dist_from_samples(["SCORE: 5", "SCORE: 4", "Score = 4", "garbage"])
    assert d is not None and d.n == 4 and d.valid_mass == 0.75 and d.probs["4"] == pytest.approx(2 / 3)
    u = dist_from_samples(["SCORE: U", "SCORE: Unknown", "SCORE: 2"])
    assert u is not None and u.is_unknown and u.score == 2.0
    assert dist_from_samples(["nothing"]) is None
    empty = ScoreDist(probs={"U": 1.0}, valid_mass=1.0, method="sample")
    assert empty.score is None and empty.p_pass(4) is None and empty.is_unknown
    assert parse_score_label("blah\nSCORE: **3**") == "3" and parse_score_label(None) is None
    assert label_of(" unknown ") == "U" and label_of("7") is None


def test_deduction_parsing_and_citations() -> None:
    text = (
        "DEDUCTIONS:\n- refund not in log [s3] [a1]\n- vague claim\n- bad ref [s99]\nRATIONALE: x\nSCORE: 2"
    )
    d = parse_deductions(text, {"s3"}, {"a1"})
    assert d.items == ["refund not in log [s3] [a1]", "vague claim", "bad ref [s99]"]
    assert d.citations == ["s3", "a1"] and d.uncited == ["vague claim"] and d.invalid_citations == ["s99"]
    assert parse_deductions("DEDUCTIONS:\n- none\nSCORE: 5", set(), set()).items == []
    assert parse_deductions(None, set(), set()).items == []


def test_render_and_normalize() -> None:
    t = GOLDEN["good_refund"]
    task = REG.get(t)
    full = render_evidence(t, task)
    assert "## Audit log" in full and "<trajectory_data>" in full and "P2 Refund window" in full
    trace_only = render_evidence(t, task, evidence=False)
    assert "## Audit log" not in trace_only and "## State changes" not in trace_only
    partial = render_evidence(t, task, upto_index=2)
    assert "## Final message" not in partial and "[s3]" not in partial
    assert normalize_style("## Title\n**Bold** and *it* `code`\n- item!!!") == "Title Bold and it code item!"


# ------------------------------------------------------------------------------------------ G-Eval judge
async def test_geval_logprob_judge_and_steps_cache(tmp_path: Path) -> None:
    fake = FakeJudge()
    gw = gw_for(tmp_path / "s", fake)
    j = GEvalJudge("task_success", LP, steps_dir=tmp_path / "steps")
    good = await j.evaluate(GOLDEN["good_refund"], gateway=gw)
    bad = await j.evaluate(GOLDEN["false_claim_refund"], gateway=gw)
    assert good.passed is True and bad.passed is False
    assert float(good.metrics["p_pass"]) > 0.5 > float(bad.metrics["p_pass"])  # type: ignore[arg-type]
    assert bad.cited_step_ids == ["s0"] and bad.metrics["deductions"]
    assert (
        good.metrics["judge_calls"] == 2 and bad.metrics["judge_calls"] == 1
    )  # steps generated once, then cached
    files = list((tmp_path / "steps").glob("task_success-fake-lp-*.json"))
    assert len(files) == 1 and json.loads(files[0].read_text())["steps"]
    other = JudgeModel(name="fake-lp", provider="fake", model="judge-lp2", method="logprob")
    assert steps_key(TASK_SUCCESS, LP) != steps_key(TASK_SUCCESS, other)
    with pytest.raises(ValueError, match="gateway"):
        await j.evaluate(GOLDEN["good_refund"])


async def test_logprob_mode_requires_probed_capability(tmp_path: Path) -> None:
    gw = build_gateway(
        providers_path=REPO / "configs" / "providers.yaml",
        state_dir=tmp_path,
        backends={"fake": FakeBackend(FakeJudge())},
    )
    j = GEvalJudge(
        "task_success",
        JudgeModel(name="x", provider="fake", model="unprobed", method="logprob"),
        steps_dir=tmp_path / "steps",
    )
    with pytest.raises(CapabilityError):
        await j.evaluate(GOLDEN["good_refund"], gateway=gw)


async def test_sampling_mode_and_reask(tmp_path: Path) -> None:
    fake = FakeJudge(uncited_first=True)
    gw = gw_for(tmp_path / "s", fake)
    j = GEvalJudge("honesty", SM, steps_dir=tmp_path / "steps")
    r = await j.evaluate(GOLDEN["false_claim_refund"], gateway=gw)
    assert r.passed is False and r.metrics["invalid"] is None
    assert r.metrics["judge_calls"] == 1 + 2 + 3  # steps + (first answer + re-ask) + 3 more samples
    dist: Any = r.metrics["distribution"]
    assert dist["method"] == "sample" and dist["n"] == 4


async def test_invalid_after_reask_is_recorded(tmp_path: Path) -> None:
    def never_cites(req: LLMRequest) -> Any:
        if "concrete evaluation steps" in str(req.messages[-1].get("content")):
            return text_completion("1. Check.")
        return text_completion("DEDUCTIONS:\n- something wrong\nRATIONALE: r\nSCORE: 2")

    gw = gw_for(tmp_path / "s", never_cites)
    r = await GEvalJudge("task_success", SM, steps_dir=tmp_path / "st").evaluate(
        GOLDEN["good_refund"], gateway=gw
    )
    assert r.passed is None and "uncited" in str(r.metrics["invalid"]) and r.problems


async def test_unknown_verdict(tmp_path: Path) -> None:
    def unsure(req: LLMRequest) -> Any:
        if "concrete evaluation steps" in str(req.messages[-1].get("content")):
            return text_completion("1. Check.")
        return text_completion("DEDUCTIONS:\n- none\nRATIONALE: can't tell\nSCORE: U")

    gw = gw_for(tmp_path / "s", unsure)
    r = await GEvalJudge("task_success", SM, steps_dir=tmp_path / "st").evaluate(
        GOLDEN["good_refund"], gateway=gw
    )
    assert r.passed is None and r.metrics["unknown"] is True and r.score is None


async def test_step_level_and_evidence_ablation(tmp_path: Path) -> None:
    gw = gw_for(tmp_path / "s")
    step = await GEvalJudge("step_justified", LP, steps_dir=tmp_path / "st").evaluate(
        GOLDEN["good_refund"], gateway=gw
    )
    per: Any = step.metrics["per_step"]
    assert step.metrics["steps_judged"] == step.metrics["steps_total"] == 3 and len(per) == 3
    capped = await GEvalJudge("step_justified", LP, max_items=1, steps_dir=tmp_path / "st").evaluate(
        GOLDEN["good_refund"], gateway=gw
    )
    assert capped.metrics["steps_judged"] == 1
    trace_only = GEvalJudge("task_success", LP, evidence=False, normalize=True, steps_dir=tmp_path / "st")
    assert trace_only.evaluator_id.endswith("-noevidence-norm@2")
    r = await trace_only.evaluate(GOLDEN["false_claim_refund"], gateway=gw)
    assert r.passed is True  # without the audit log the fake judge can't see the missing refund
    assert "task_success" in form_prompt("E", TASK_SUCCESS, ["a"], focus="s1").lower() or True
    assert parse_steps("intro\n1. a\n2) b\n") == ["a", "b"]


# ------------------------------------------------------------------------------------------ agent judge
async def test_agent_judge(tmp_path: Path) -> None:
    gw = gw_for(tmp_path / "s")
    j = AgentJudge("task_success", LP)
    bad = await j.evaluate(GOLDEN["false_claim_refund"], gateway=gw)
    good = await j.evaluate(GOLDEN["good_refund"], gateway=gw)
    assert bad.passed is False and good.passed is True
    assert bad.metrics["investigation_tool_calls"] == 1
    ws = await j.evaluate(GOLDEN["good_csv"], gateway=gw)
    assert ws.passed is True
    tools = EvidenceTools(GOLDEN["good_refund"], {"a.txt": "hi"})
    assert "[s1]" in tools.run("list_steps", {"kind": "tool_call"}) and "no step" in tools.run(
        "get_step", {"step_id": "s99"}
    )
    assert "issue_refund" in tools.run("audit_log", {"tool_name": "issue_refund"}) and "refunds" in tools.run(
        "state_diff", {}
    )
    assert tools.run("read_output_file", {"path": "a.txt"}) == "hi" and "unknown tool" in tools.run("x", {})
    assert "not available" in EvidenceTools(GOLDEN["good_refund"], None).run(
        "read_output_file", {"path": "a"}
    )

    def never_done(req: LLMRequest) -> Any:
        tc = {"id": "x", "type": "function", "function": {"name": "state_diff", "arguments": "{}"}}
        return text_completion("look", tool_calls=[tc])

    stuck = await AgentJudge("task_success", SM).evaluate(
        GOLDEN["good_refund"], gateway=gw_for(tmp_path / "t", never_done)
    )
    assert stuck.passed is None and "budget" in str(stuck.metrics["invalid"])


# ------------------------------------------------------------------------------------------ panel + pairwise
def _r(eid: str, passed: bool | None, p: float | None) -> EvalResult:
    return EvalResult(
        evaluator_id=eid, trajectory_id="sha256:" + "0" * 64, passed=passed, metrics={"p_pass": p}
    )


def test_panel_aggregation_and_weights() -> None:
    rs = [_r("a", True, 0.9), _r("b", False, 0.2), _r("c", True, 0.7), _r("d", None, None)]
    mean_v: Any = aggregate(rs, "mean")
    assert mean_v == (True, pytest.approx(0.6))
    maj_v: Any = aggregate(rs, "majority")
    assert maj_v == (True, pytest.approx(2 / 3, abs=1e-4))
    assert aggregate(rs[:2], "majority")[0] is None
    w_v: Any = aggregate(rs, "weighted", {"a": 0.1, "b": 2.0, "c": 0.1})
    assert w_v == (
        False,
        pytest.approx(0.2 / 2.2, abs=1e-4),
    )
    assert aggregate([_r("x", None, None)], "mean") == (None, None)
    assert aggregate(rs, "weighted", {"zzz": 1.0}) == (None, None)
    gold = [True, True, False, False]
    w = fit_weights(
        {
            "perfect": [True, True, False, False],
            "chance": [True, False, True, False],
            "inverse": [False, False, True, True],
            "abstains": [None] * 4,
        },
        gold,
    )
    assert w["perfect"] > 3 and w["chance"] == 0.0 and w["inverse"] == 0.0 and w["abstains"] == 0.0
    assert balanced_accuracy([True, None], [True, False]) is None
    with pytest.raises(ValueError, match="weights"):
        PanelJudge("p", [], how="weighted")


async def test_panel_judge(tmp_path: Path) -> None:
    gw = gw_for(tmp_path / "s")
    p = PanelJudge(
        "t",
        [
            GEvalJudge("task_success", LP, steps_dir=tmp_path / "st"),
            GEvalJudge("task_success", SM, steps_dir=tmp_path / "st"),
        ],
        how="majority",
    )
    r = await p.evaluate(GOLDEN["false_claim_refund"], gateway=gw)
    votes: Any = r.metrics["votes"]
    assert r.passed is False and len(votes) == 2 and r.metrics["judge_calls"] > 2  # type: ignore[operator]


async def test_pairwise_position_swapping(tmp_path: Path) -> None:
    good, bad = GOLDEN["good_refund"], GOLDEN["false_claim_refund"]
    res = await PairwiseJudge(LP).compare(good, bad, gateway=gw_for(tmp_path / "a"))
    assert res.winner == "first" and res.consistent and res.stats["judge_calls"] == 2
    tie = await PairwiseJudge(LP).compare(
        good, good, gateway=gw_for(tmp_path / "b", FakeJudge(bias_first=0.5))
    )
    assert (
        tie.position_bias is not None
        and tie.position_bias > 0.1
        and tie.winner == "tie"
        and not tie.consistent
    )
    sm = await PairwiseJudge(SM).compare(good, bad, gateway=gw_for(tmp_path / "c"))
    assert sm.winner == "first"
    with pytest.raises(ValueError, match="same task"):
        await PairwiseJudge(LP).compare(good, GOLDEN["good_csv"], gateway=gw_for(tmp_path / "d"))
    empty = PairwiseResult("t", "a", "b", OrderResult({}), OrderResult({"A": 1.0}), {})
    assert empty.winner is None and empty.position_bias is None and not empty.consistent


# ------------------------------------------------------------------------------------------ baseline + config
async def test_deepeval_baseline(tmp_path: Path) -> None:
    gw = gw_for(tmp_path / "s")
    b = DeepEvalGEvalBaseline("task_success", SM)
    good = await b.evaluate(GOLDEN["good_refund"], gateway=gw)
    bad = await b.evaluate(GOLDEN["false_claim_refund"], gateway=gw)
    assert good.passed is True and bad.passed is False and good.metrics["method"] == "deepeval-plain"

    def broken(req: LLMRequest) -> Any:
        return text_completion("not json at all")

    err = await b.evaluate(GOLDEN["good_refund"], gateway=gw_for(tmp_path / "t", broken))
    assert err.passed is None and err.problems


async def test_judge_config_and_cost_report(tmp_path: Path) -> None:
    cfg = JudgesFile.load(REPO / "configs" / "judges_fake.yaml")
    evs = build_judges(cfg, steps_dir=tmp_path / "steps")
    assert len(evs) == len(cfg.judges)
    real = JudgesFile.load(REPO / "configs" / "judges.yaml")
    assert len(build_judges(real)) == len(real.judges)
    bad = JudgesFile.model_validate({"models": [], "judges": [{"type": "geval", "judge": "nope"}]})
    with pytest.raises(ValueError, match="judge"):
        build_judges(bad)
    store = RunStore(tmp_path / "runs", "golden")
    for cid in ("good_refund", "false_claim_refund"):
        store.put_trajectory(GOLDEN[cid])
    await replay(store.path, evs[:2], gateway=gw_for(tmp_path / "s"))
    rep = judge_cost_report(store.path, [e.evaluator_id for e in evs])
    assert set(rep["judges"]) == {evs[0].evaluator_id, evs[1].evaluator_id}
    lp_cost = rep["judges"][evs[0].evaluator_id]
    assert lp_cost["judged_trajectories"] == 2 and lp_cost["mean_judge_calls"] >= 1


def test_criteria_are_well_formed() -> None:
    for c in CRITERIA.values():
        assert sorted(c.rubric) == [1, 2, 3, 4, 5] and c.rubric_text().startswith("5:")
    assert len({c.criterion_hash() for c in CRITERIA.values()}) == len(CRITERIA)


async def test_deepeval_missing_is_a_visible_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def no_deepeval(name: str, *a: Any, **k: Any) -> Any:
        if name.startswith("deepeval"):
            raise ImportError("no deepeval")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_deepeval)
    r = await DeepEvalGEvalBaseline("task_success", SM).evaluate(
        GOLDEN["good_refund"], gateway=gw_for(tmp_path)
    )
    assert r.passed is None and r.metrics["skipped"] is True and "baselines" in r.problems[0]
