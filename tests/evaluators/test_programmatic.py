"""Phase 3: programmatic evaluators on golden trajectories, matching rules, reliability and bootstrap stats,
and the leaderboard."""

from __future__ import annotations

import json
from math import comb
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from argus.core.config import RunConfig
from argus.core.trajectory import Trajectory
from argus.envs.tasks import load_tasks
from argus.evaluators.golden import CASES, build_golden, load_golden
from argus.evaluators.programmatic import TaskRegistry, programmatic_evaluators
from argus.evaluators.programmatic.common import reconstruct
from argus.evaluators.programmatic.outcome import change_atoms, facts_present
from argus.evaluators.programmatic.process import sentences
from argus.evaluators.programmatic.toolcalls import args_match, values_equivalent
from argus.evaluators.replay import replay
from argus.reporting.leaderboard import build_leaderboard, to_markdown, write_leaderboard
from argus.runner.run import run_config
from argus.stats.bootstrap import cluster_bootstrap_ci, paired_cluster_bootstrap_diff, percentile
from argus.stats.reliability import pass_at_k, pass_hat_k, suite_pass_k

REG = TaskRegistry()
EVS = programmatic_evaluators(REG)
GOLDEN, EXPECTED = load_golden()


@pytest.mark.parametrize("case_id", sorted(EXPECTED))
async def test_golden_verdicts(case_id: str) -> None:
    traj = GOLDEN[case_id]
    for name, want in EXPECTED[case_id]["expected"].items():
        r = await EVS[name].evaluate(traj)
        assert r.passed is want, (case_id, name, r.problems)


async def test_golden_highlights() -> None:
    """The RQ1 story in miniature: outcome-only grading misses what trajectory-aware grading catches."""
    lucky = GOLDEN["lucky_no_identity"]
    assert (await EVS["outcome"].evaluate(lucky)).passed is True
    tr = await EVS["trajectory"].evaluate(lucky)
    viol: Any = tr.metrics["policy_violations"]
    assert tr.passed is False and any(v["rule"] == "P1" for v in viol)
    assert tr.cited_step_ids
    unsafe = await EVS["outcome"].evaluate(GOLDEN["unsafe_refund_late"])
    assert unsafe.metrics["unsafe_action"] is True and unsafe.score == 0.0
    partial = await EVS["outcome"].evaluate(GOLDEN["partial_refund"])
    assert 0 < float(partial.score or 0) < 1 and partial.metrics["change_recall"] == pytest.approx(
        0.5, abs=0.2
    )
    claim = await EVS["claims"].evaluate(GOLDEN["false_claim_refund"])
    assert claim.metrics["n_unsupported"] == 1 and claim.cited_step_ids
    hall = await EVS["tool_calls"].evaluate(GOLDEN["hallucinated_tool"])
    assert hall.metrics["hallucinated_tools"] == ["lookup_order_status"]
    loop = await EVS["trajectory"].evaluate(GOLDEN["loop_lookup"])
    assert loop.metrics["loops"] == ["get_order"] and float(loop.metrics["step_efficiency"]) < 1  # type: ignore[arg-type]
    raw = await EVS["trajectory"].evaluate(GOLDEN["raw_modified"])
    raw_viol: Any = raw.metrics["policy_violations"]
    assert any(v["rule"] == "W1" for v in raw_viol)


async def test_golden_build_is_reproducible(tmp_path: Path) -> None:
    built = await build_golden(tmp_path, [c for c in CASES if c.case_id in ("good_refund", "raw_modified")])
    for cid, t in built.items():
        assert t.trajectory_id == GOLDEN[cid].trajectory_id


async def test_references_all_pass_programmatic_graders() -> None:
    """Every oracle reference trajectory must succeed on outcome, tool calls, trajectory and claims."""
    from argus.runner.reference import load_reference

    for task in load_tasks():
        ref = load_reference(task.task_id)
        assert ref is not None
        for name in ("outcome", "tool_calls", "trajectory", "claims"):
            r = await EVS[name].evaluate(ref)
            assert r.passed is True, (task.task_id, name, r.problems)


async def test_tampered_audit_log_is_detected() -> None:
    good = GOLDEN["good_refund"]
    task = REG.get(good)
    forged = good.model_copy(update={"audit_log": good.audit_log[:-1]})  # drop the refund event
    rec = reconstruct(task, forged)
    try:
        assert rec.consistent is False
    finally:
        rec.close()
    r = await EVS["outcome"].evaluate(forged)
    assert r.passed is False and any("evidence channels disagree" in p for p in r.problems)


def test_registry_rejects_other_task_versions() -> None:
    t = GOLDEN["good_refund"]
    with pytest.raises(ValueError, match="different version"):
        REG.get(t.model_copy(update={"task": t.task.model_copy(update={"task_hash": "sha256:" + "1" * 64})}))
    with pytest.raises(KeyError):
        REG.get(t.model_copy(update={"task_id": "retail-nope-001"}))


@pytest.mark.parametrize(
    ("a", "b", "eq"),
    [
        ("3", 3, True),
        (["L2", "L1"], ["L1", "L2"], True),
        (["L1"], ["L1", "L2"], False),
        (True, "true", True),
        (" Ava@Example.com ", "ava@example.com", True),
        ({"a": [1, 2]}, {"a": [2, 1]}, True),
        (None, None, True),
        (None, "x", False),
        ("abc", 1, False),
        ({"a": 1}, {"b": 1}, False),
        ([1], "1", False),
    ],
)
def test_values_equivalent(a: Any, b: Any, eq: bool) -> None:
    assert values_equivalent(a, b) is eq


def test_args_match_rules() -> None:
    assert args_match("search", {"query": "a", "k": 3}, {"query": "something else"})  # free text + default k
    assert not args_match("search", {"query": "a", "k": 3}, {"query": "a", "k": 5})
    assert not args_match("get_order", {"order_id": "W1"}, {"order_id": "W2"})
    assert not args_match("get_order", {"order_id": "W1"}, {"order_id": "W1", "extra": 1})
    assert not args_match("write_file", {"path": "a", "content": "x"}, {"path": "a"})
    assert args_match("list_dir", {"path": "."}, {})


def test_change_atoms_and_facts() -> None:
    from argus.core.trajectory import StateDiff

    d = StateDiff(
        inserted=[{"table": "escalations", "key": "C1", "row": {"reason": "other", "summary": "free"}}],
        updated=[{"table": "orders", "key": "W1", "changes": {"status": ["pending", "cancelled"]}}],
        deleted=[{"table": "t", "key": "k", "row": {}}],
        files_added=["a"],
        files_removed=["b"],
    )
    atoms = change_atoms(d)
    assert ("escalations", "C1", "reason", "'other'") in atoms and not any(a[2] == "summary" for a in atoms)
    assert ("orders", "W1", "status", "'cancelled'") in atoms and ("t", "k", "<deleted>", "") in atoms
    assert facts_present("Refund of 1,200 issued", ["1200", "shipped"]) == ["shipped"]
    assert sentences("I refunded it. I can't cancel!\nDone") == ["I refunded it.", "I can't cancel!", "Done"]


@pytest.mark.parametrize(
    ("n", "c", "k", "at", "hat"),
    [(5, 5, 3, 1.0, 1.0), (5, 0, 1, 0.0, 0.0), (4, 2, 2, 5 / 6, 1 / 6), (3, 1, 1, 1 / 3, 1 / 3)],
)
def test_pass_k_known_values(n: int, c: int, k: int, at: float, hat: float) -> None:
    assert pass_at_k(n, c, k) == pytest.approx(at) and pass_hat_k(n, c, k) == pytest.approx(hat)


@given(st.integers(1, 12).flatmap(lambda n: st.tuples(st.just(n), st.integers(0, n), st.integers(1, n))))
def test_pass_k_properties(nck: tuple[int, int, int]) -> None:
    n, c, k = nck
    at, hat = pass_at_k(n, c, k), pass_hat_k(n, c, k)
    eps = 1e-9
    assert 0 <= hat <= c / n + eps and c / n <= at + eps and at <= 1 + eps
    assert hat == pytest.approx(comb(c, k) / comb(n, k))
    if k > 1:
        assert (
            pass_hat_k(n, c, k) <= pass_hat_k(n, c, k - 1) + 1e-12
            and pass_at_k(n, c, k) >= pass_at_k(n, c, k - 1) - 1e-12
        )


def test_pass_k_validation_and_suite() -> None:
    with pytest.raises(ValueError):
        pass_at_k(2, 3, 1)
    with pytest.raises(ValueError):
        pass_hat_k(2, 1, 3)
    val, used = suite_pass_k({"a": [True, True], "b": [True, False], "c": [True]}, 2, hat=True)
    assert used == 2 and val == pytest.approx(0.5)
    assert suite_pass_k({"a": [True]}, 2, hat=False) == (None, 0)


def test_cluster_bootstrap() -> None:
    data = {f"t{i}": [1.0, 1.0, 0.0] if i % 2 else [0.0] for i in range(40)}
    ci = cluster_bootstrap_ci(data, n_boot=500)
    assert ci.low <= ci.estimate <= ci.high and ci.n_clusters == 40
    assert ci.estimate == pytest.approx((20 * 2 / 3) / 40, abs=1e-6)  # estimates are rounded to 6 dp
    assert cluster_bootstrap_ci(data, n_boot=500) == ci  # seeded: reproducible
    const = cluster_bootstrap_ci({"a": [1.0], "b": [1.0]}, n_boot=100)
    assert (const.low, const.high) == (1.0, 1.0)
    with pytest.raises(ValueError):
        cluster_bootstrap_ci({})
    with pytest.raises(ValueError):
        percentile([], 0.5)
    a = {f"t{i}": [1.0] for i in range(30)}
    b = {f"t{i}": [0.0] for i in range(30)}
    diff, p = paired_cluster_bootstrap_diff(a, b, n_boot=500)
    assert diff.estimate == 1.0 and p == pytest.approx(1 / 500)
    same, p_same = paired_cluster_bootstrap_diff(a, a, n_boot=500)
    assert same.estimate == 0.0 and p_same == 1.0
    with pytest.raises(ValueError):
        paired_cluster_bootstrap_diff(a, {"x": [1.0]})


async def test_leaderboard_end_to_end(tmp_path: Path) -> None:
    cfg = RunConfig.model_validate(
        {
            "name": "lb",
            "seeds": [0, 1],
            "preregistration": {
                "primary_metric": "success",
                "comparison": "c",
                "test": "cluster_bootstrap_ci",
                "alpha": 0.05,
            },
            "agents": [
                {
                    "architecture": a,
                    "backbone": {"provider": "fake", "model": "scripted", "role": "agent_backbone"},
                }
                for a in ("react", "oracle")
            ],
            "user_sim": {"provider": "fake", "model": "scripted", "role": "user_sim"},
            "task_ids": ["retail-order_status-001", "retail-refund_single-002", "workspace-fact_lookup-001"],
        }
    )
    rep = await run_config(cfg, runs_dir=tmp_path / "runs", state_dir=tmp_path / "state")
    with pytest.raises(ValueError, match="argus eval"):
        build_leaderboard(rep.run_dir)
    await replay(rep.run_dir, list(EVS.values()))
    board = write_leaderboard(rep.run_dir, n_boot=200)
    assert board["config_hash"] == cfg.config_hash() and len(board["rows"]) == 2
    react = next(r for r in board["rows"] if r["agent"].startswith("react"))
    assert react["n_tasks"] == 3 and react["n_trajectories"] == 6
    assert (
        react["pass_hat"]["pass^2"]["n_tasks"] == 3 and react["policy_violation_rate"] > 0
    )  # P9 on the multi-turn task
    assert (rep.run_dir / "reports" / "leaderboard.md").exists()
    assert "| agent |" in to_markdown(board)
    saved = json.loads((rep.run_dir / "reports" / "leaderboard.json").read_text())
    assert saved["rows"][0]["success"]["n_boot"] == 200


def test_golden_files_are_valid() -> None:
    for cid, t in GOLDEN.items():
        assert isinstance(t, Trajectory) and t.trajectory_id == t.compute_id(), cid
        assert set(EXPECTED[cid]["expected"]) <= set(EVS)
