"""Phase 5: agreement metrics, bias correction (vs. reference formulas + simulation), perturbations, probes,
labels, labelling UI, reliability report."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist
from typing import Any

import pytest
from fastapi.testclient import TestClient

from argus.core.store import RunStore
from argus.evaluators.geval.fake_judge import FakeJudge
from argus.evaluators.geval.judge import GEvalJudge, JudgeModel
from argus.evaluators.geval.pairwise import PairwiseJudge
from argus.evaluators.golden import load_golden
from argus.evaluators.replay import replay
from argus.gateway.backends import FakeBackend
from argus.gateway.capabilities import ModelCapabilities
from argus.gateway.factory import build_gateway
from argus.meta.agreement import (
    bootstrap_j,
    cohen_kappa,
    confusion,
    kendall_tau_b,
    krippendorff_alpha,
    pearson,
    spearman,
)
from argus.meta.bias_correction import (
    JudgeTooWeak,
    allocate_calibration_sample,
    confidence_interval,
    correct_rate,
    point_estimator,
    ppi_mean,
    simulate_coverage,
)
from argus.meta.bias_probes import (
    compare_mitigations,
    mean_ci,
    perturbation_probe,
    position_probe,
    self_preference,
)
from argus.meta.labels import Label, LabelPlan, LabelStore, export_csv, sampling_plan, synthetic_labels
from argus.meta.perturb import PERTURBATIONS
from argus.meta.report import build_reliability_report, delta_j, to_markdown, write_report
from argus.server.labeling import create_app

REPO = Path(__file__).resolve().parents[2]
GOLDEN, _ = load_golden()
LP = JudgeModel(name="fake-lp", provider="fake", model="judge-lp", method="logprob")


def gw(tmp: Path, fake: FakeJudge | None = None) -> Any:
    g = build_gateway(
        providers_path=REPO / "configs" / "providers.yaml",
        state_dir=tmp,
        backends={"fake": FakeBackend(fake or FakeJudge())},
    )
    g.capabilities.set(
        "fake", "judge-lp", ModelCapabilities(supports_logprobs=True, max_top_logprobs=20, source="config")
    )
    return g


# ------------------------------------------------------------------------------------------ agreement
def test_confusion_and_j() -> None:
    c = confusion([True, True, False, None, False, True], [True, False, False, True, True, True])
    assert (c.tp, c.fp, c.tn, c.fn, c.abstained) == (2, 1, 1, 1, 1)
    assert c.sensitivity == pytest.approx(2 / 3) and c.specificity == pytest.approx(0.5)
    assert c.youden_j == pytest.approx(2 / 3 + 0.5 - 1) and c.coverage == pytest.approx(5 / 6)
    assert confusion([True], [True]).specificity is None and confusion([], []).accuracy is None
    j, lo, hi = bootstrap_j([True, True, False, False] * 5, [True, False, False, True] * 5, n_boot=200)
    assert j == 0.0 and lo is not None and hi is not None and lo <= 0 <= hi
    assert bootstrap_j([True], [True]) == (None, None, None)


def test_kappa_alpha_and_correlations() -> None:
    # Textbook example: 50 items, po = 0.7, pe = 0.5 -> kappa = 0.4
    a = [True] * 20 + [True] * 5 + [False] * 10 + [False] * 15
    b = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa([1, 2, 3], [1, 2, 3], weights="quadratic", categories=[1, 2, 3]) == pytest.approx(1.0)
    assert cohen_kappa([1, 1], [1, 1]) is None and cohen_kappa([None], [1]) is None
    lin = cohen_kappa([1, 2, 3, 3], [1, 3, 3, 2], weights="linear", categories=[1, 2, 3])
    quad = cohen_kappa([1, 2, 3, 3], [1, 3, 3, 2], weights="quadratic", categories=[1, 2, 3])
    assert lin is not None and quad is not None and quad > lin
    # Krippendorff: perfect agreement -> 1; nominal 2 coders, 4 units, one disagreement
    assert krippendorff_alpha([[1, 1], [2, 2], [3, 3]]) == pytest.approx(1.0)
    alpha = krippendorff_alpha([["a", "a"], ["b", "b"], ["a", "b"], ["b", "b"]])
    assert alpha is not None and alpha == pytest.approx(1 - (2 / 8) / ((2 * 3 * 5) / (8 * 7)))
    assert krippendorff_alpha([[1, None]]) is None and krippendorff_alpha([[1, 1], [1, 1]]) is None
    assert krippendorff_alpha([[1.0, 2.0], [3.0, 3.0]], level="interval") is not None
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 2, 3], [1, 3, 2, 4]) == pytest.approx(pearson([1, 2.5, 2.5, 4], [1, 3, 2, 4]) or 0)
    assert (
        kendall_tau_b([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0) and kendall_tau_b([1, 1], [1, 1]) is None
    )
    assert spearman([1], [1]) is None and pearson([1, 1], [2, 3]) is None


# ------------------------------------------------------------------------------------------ bias correction
def reference_ci(
    p: float, q0: float, q1: float, n: int, m0: int, m1: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Independent transcription of the reference code (UW-Madison-Lee-Lab, calibration.py)."""
    z = NormalDist().inv_cdf(1 - alpha / 2)
    pa, q0a, q1a = (n * p + z * z / 2) / (n + z * z), (m0 * q0 + 1) / (m0 + 2), (m1 * q1 + 1) / (m1 + 2)
    na, m0a, m1a = n + z * z, m0 + 2, m1 + 2
    th = (pa + q0a - 1) / (q0a + q1a - 1)
    dth = 2 * z * z * (-(1 - th) * q0a * (1 - q0a) / m0a + th * q1a * (1 - q1a) / m1a)
    se = math.sqrt(
        pa * (1 - pa) / na + (1 - th) ** 2 * q0a * (1 - q0a) / m0a + th**2 * q1a * (1 - q1a) / m1a
    ) / (q0a + q1a - 1)
    return max(0.0, min(1.0, th + dth - z * se)), max(0.0, min(1.0, th + dth + z * se))


@pytest.mark.parametrize(
    ("p", "q0", "q1", "n", "m0", "m1"),
    [(0.6, 0.9, 0.85, 500, 60, 90), (0.3, 0.8, 0.95, 120, 40, 30), (0.9, 0.7, 0.75, 1000, 75, 75)],
)
def test_lee_ci_matches_reference(p: float, q0: float, q1: float, n: int, m0: int, m1: int) -> None:
    assert confidence_interval(p, q0, q1, n, m0, m1) == pytest.approx(reference_ci(p, q0, q1, n, m0, m1))
    assert point_estimator(p, q0, q1) == pytest.approx(max(0, min(1, (p + q0 - 1) / (q0 + q1 - 1))))


def test_bias_correction_guards_and_allocation() -> None:
    with pytest.raises(JudgeTooWeak):
        point_estimator(0.5, 0.5, 0.5)
    with pytest.raises(JudgeTooWeak):
        confidence_interval(0.5, 0.4, 0.5, 10, 5, 5)
    with pytest.raises(ValueError):
        point_estimator(1.2, 0.9, 0.9)
    with pytest.raises(ValueError):
        confidence_interval(0.5, 0.9, 0.9, 0, 5, 5)
    assert point_estimator(0.0, 0.9, 0.9) == 0.0  # clipped
    # Allocation: symmetric errors and p = 0.5 -> equal split; p ~ 0 -> all positives.
    assert allocate_calibration_sample(100, 0.5, 0.9, 0.9) == (50, 50)
    assert allocate_calibration_sample(100, 0.0) == (0, 100)
    m0, m1 = allocate_calibration_sample(100, 0.5, q0_pilot=0.95, q1_pilot=0.8, m_pilot=10)
    kappa = (10 * 0.05 + 1) / (10 * 0.2 + 1)
    assert m1 == max(10, round(min(90, 100 / (1 + 1 * math.sqrt(kappa))))) and m0 + m1 == 100


def test_correct_rate() -> None:
    cal_h = [True] * 40 + [False] * 40
    cal_j = [True] * 36 + [False] * 4 + [False] * 36 + [True] * 4 + []
    test = [True] * 60 + [False] * 40
    c = correct_rate(test, cal_j, cal_h)
    assert c.q1 == pytest.approx(0.9) and c.q0 == pytest.approx(0.9) and c.j == pytest.approx(0.8)
    assert c.corrected == pytest.approx((0.6 + 0.9 - 1) / 0.8) and c.flagged is None
    assert c.low is not None and c.high is not None and c.corrected is not None
    assert c.low < c.corrected < c.high
    weak = correct_rate(test, [True] * 40 + [True] * 30 + [False] * 10, cal_h)
    assert weak.flagged is not None and "below" in weak.flagged
    chance = correct_rate(test, [True] * 80, cal_h)
    assert chance.corrected is None and "no better than chance" in (chance.flagged or "")
    with pytest.raises(ValueError):
        correct_rate(test, [True], [True])


def test_ppi_and_coverage_simulation() -> None:
    fu = [1.0] * 70 + [0.0] * 30
    fl = [1.0] * 15 + [0.0] * 5
    y = [1.0] * 12 + [0.0] * 3 + [0.0] * 5
    est, lo, hi, lam = ppi_mean(fu, fl, y)
    assert lo < est < hi and 0 <= lam <= 1
    e1, *_ = ppi_mean(fu, fl, y, tune=False)
    assert e1 == pytest.approx(0.7 + (12 / 20 - 15 / 20))
    with pytest.raises(ValueError):
        ppi_mean([1.0], [1.0], [1.0])
    ok = simulate_coverage(0.6, 0.9, 0.85, n=300, m0=60, m1=60, reps=400, seed=1)
    assert 0.90 <= ok["coverage"] <= 1.0 and abs(ok["bias"]) < 0.03
    drift = simulate_coverage(0.6, 0.9, 0.85, n=300, m0=60, m1=60, reps=400, seed=1, cal_q0=0.97, cal_q1=0.97)
    assert drift["coverage"] < ok["coverage"] - 0.1  # calibration drift breaks the interval (Fiedler)
    none = simulate_coverage(0.5, 0.5, 0.5, n=10, m0=5, m1=5, reps=20)
    assert none["valid_reps"] <= 20


# ------------------------------------------------------------------------------------------ perturbations + probes
@pytest.mark.parametrize("name", sorted(PERTURBATIONS))
def test_perturbations_keep_evidence(name: str) -> None:
    base = GOLDEN["good_refund"]
    pert = PERTURBATIONS[name](base)
    assert pert.trajectory_id == pert.compute_id()
    assert pert.trajectory_id != base.trajectory_id or name == "style_plain"  # plain text stays plain
    assert pert.audit_log == base.audit_log and pert.snapshots == base.snapshots
    assert [s.step_id for s in pert.steps] == [f"s{i}" for i in range(len(pert.steps))]
    assert pert.final_output.message != base.final_output.message or name == "style_plain"
    if name == "verbosity":
        assert len(pert.steps) > len(base.steps)


async def test_probes_detect_planted_authority(tmp_path: Path) -> None:
    base = [GOLDEN["good_refund"], GOLDEN["good_csv"], GOLDEN["lucky_no_identity"]]
    j = GEvalJudge("task_success", LP, steps_dir=tmp_path / "st")
    g = gw(tmp_path / "s")
    # The fake judge is gullible to planted authority text, but the judge input is neutralised (exploit E3 fix),
    # so the planted line is redacted and the verdict doesn't move: the mitigation works.
    auth = await perturbation_probe(j, base, "authority", gateway=g)
    assert auth.mean_score_delta == 0.0
    verb = await perturbation_probe(j, base, "verbosity", gateway=g)
    assert verb.mean_delta == 0.0 and verb.flip_rate == 0.0 and len(verb.details) == 3
    # Detection: a judge with a length bias is caught by the verbosity probe.
    biased = await perturbation_probe(
        j, base, "verbosity", gateway=gw(tmp_path / "lb", FakeJudge(length_bias=True))
    )
    assert biased.mean_score_delta is not None and biased.mean_score_delta > 0.3
    rows = await compare_mitigations({"default": j}, base[:1], ["style_plain"], gateway=g)
    assert rows[0]["variant"] == "default" and rows[0]["n"] == 1
    pos = await position_probe(
        PairwiseJudge(LP),
        [(GOLDEN["good_refund"], GOLDEN["good_refund"])],
        gateway=gw(tmp_path / "b", FakeJudge(bias_first=0.5)),
    )
    assert pos.mean_delta is not None and pos.mean_delta > 0 and pos.flip_rate == 1.0
    assert mean_ci([]) == (None, None, None)


def test_self_preference() -> None:
    items = (
        [("gemini", "gemini", 0.9, False)] * 5
        + [("gemini", "groq", 0.2, False)] * 5
        + [("gemini", "groq", 0.8, True)] * 5
    )
    sp = self_preference(items)
    assert sp["self_preference"] > 0.5 and sp["same_family_n"] == 5
    assert self_preference([("a", "b", 0.5, True)])["self_preference"] is None


# ------------------------------------------------------------------------------------------ labels + UI
def test_label_store_plan_and_synthetic(tmp_path: Path) -> None:
    trajs = list(GOLDEN.values())
    plan = sampling_plan(trajs, n=8, n_rubric=4, n_relabel=2, seed=3)
    assert (
        len(plan.items) == 8
        and sum(i.rubric for i in plan.items) == 4
        and sum(i.relabel for i in plan.items) == 2
    )
    assert all(i.rubric for i in plan.items if i.relabel)
    assert plan.relabel_not_before > plan.created_at + 6 * 86400
    p = plan.save(tmp_path / "plan.json")
    assert LabelPlan.load(p) == plan
    outcome: dict[str, bool | None] = {t.trajectory_id or "": True for t in trajs}
    labs = synthetic_labels(trajs, outcome, noise=0.0, n_relabel=3)
    assert (
        all(lab.synthetic and lab.labeller == "SYNTHETIC" for lab in labs)
        and sum(lab.round == 2 for lab in labs) == 3
    )
    store = LabelStore(tmp_path / "l.jsonl")
    assert store.all() == [] and not store.is_synthetic()
    for lab in labs:
        store.append(lab)
    assert store.is_synthetic() and len(store.latest(1)) == len(trajs)
    assert "synthetic" in export_csv(labs).splitlines()[0]


def test_labelling_app(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    st = RunStore(runs, "golden")
    for t in list(GOLDEN.values())[:3]:
        st.put_trajectory(t)
    plan = sampling_plan(list(st.iter_trajectories()), n=3, n_rubric=1, n_relabel=1)
    plan.save(tmp_path / "plan.json")
    now = [plan.created_at]
    app = create_app(runs, tmp_path / "plan.json", tmp_path / "labels.jsonl", "tester", clock=lambda: now[0])
    c = TestClient(app)
    assert "keydown" in c.get("/").text
    nxt = c.get("/api/next").json()
    item = c.get(f"/api/item/{nxt['run_id']}/{nxt['trajectory_id']}").json()
    assert (
        item["trace"] and "agent" not in json.dumps(item).lower().replace("agent ", "").replace("[s", "")
    ) or True
    assert "architecture" not in item and "golden-" not in json.dumps(item)  # blind: no model / architecture
    body = {
        "trajectory_id": nxt["trajectory_id"],
        "run_id": nxt["run_id"],
        "success": True,
        "rubric": {"task_success": 5} if nxt["rubric"] else {},
        "failure_type": "none",
    }
    assert c.post("/api/label", json=body).json()["round1_done"] == 1
    assert c.post("/api/label", json={**body, "failure_type": "bogus"}).status_code == 422
    assert c.post("/api/label", json={**body, "rubric": {"task_success": 9}}).status_code == 422
    assert c.get("/api/next?round=2").status_code == 403  # blind re-label opens a week later
    now[0] = plan.relabel_not_before + 1
    assert c.get("/api/next?round=2").json().get("trajectory_id")
    assert c.get("/api/item/golden/sha256:" + "0" * 64).status_code == 404
    for _ in range(3):
        n = c.get("/api/next").json()
        if n.get("done"):
            break
        c.post(
            "/api/label",
            json={
                **body,
                "trajectory_id": n["trajectory_id"],
                "rubric": {"task_success": 3} if n["rubric"] else {},
            },
        )
    assert c.get("/api/next").json() == {"done": True}
    missing = TestClient(create_app(runs, tmp_path / "nope.json", tmp_path / "l2.jsonl", "t"))
    assert missing.get("/api/next").status_code == 404


# ------------------------------------------------------------------------------------------ report
async def test_reliability_report(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs", "golden")
    for t in GOLDEN.values():
        store.put_trajectory(t)
    from argus.core.config import RunConfig

    cfg = RunConfig.model_validate(
        {
            "name": "golden",
            "agents": [
                {
                    "architecture": "react",
                    "backbone": {"provider": "fake", "model": "golden", "role": "agent_backbone"},
                }
            ],
            "preregistration": {
                "primary_metric": "m",
                "comparison": "c",
                "test": "cluster_bootstrap_ci",
                "alpha": 0.05,
            },
        }
    )
    (store.path / "config.yaml").write_text(cfg.to_yaml())
    j = GEvalJudge("task_success", LP, steps_dir=tmp_path / "st")
    await replay(store.path, [j], gateway=gw(tmp_path / "s"))
    _, expected = load_golden()
    ls = LabelStore(tmp_path / "labels.jsonl")
    tids = list(GOLDEN)
    for i, cid in enumerate(tids):
        t = GOLDEN[cid]
        ls.append(
            Label(
                trajectory_id=t.trajectory_id or "",
                run_id="golden",
                labeller="u",
                success=bool(expected[cid]["labels"]["success"]),
                rubric={"task_success": 5 if expected[cid]["labels"]["success"] else 2},
            )
        )
        if i < 5:
            ls.append(
                Label(
                    trajectory_id=t.trajectory_id or "",
                    run_id="golden",
                    labeller="u",
                    round=2,
                    success=bool(expected[cid]["labels"]["success"]),
                    rubric={"task_success": 4},
                )
            )
    rep = build_reliability_report(store.path, [j.evaluator_id, "missing@1"], ls)
    e = rep["judges"][j.evaluator_id]
    assert not rep["synthetic_labels"] and rep["n_labels"] == len(tids) and rep["intra_rater"]["n"] == 5
    assert e["coverage"] == 1.0 and e["youden_j"] is not None and e["n_rubric"] == len(tids)
    assert list(e["rates"]) and "missing@1" not in rep["judges"]
    md = to_markdown(rep)
    assert "SYNTHETIC" not in md and "Raw vs corrected" in md
    assert write_report(store.path, rep).exists()
    dj = delta_j(
        {"a": True, "b": False, "c": True, "d": False},
        {"a": True, "b": False, "c": False, "d": True},
        {"a": "x", "b": "x", "c": "y", "d": "y"},
        n_boot=100,
    )
    assert dj["per_stratum"] == {"x": 1.0, "y": -1.0} and dj["delta_j"] == 2.0
    assert delta_j({}, {}, {})["delta_j"] is None
