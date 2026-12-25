"""The committed task suite: counts, strata minimums, gold states, artifact checks, references."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from argus.core.trajectory import Trajectory
from argus.envs.artifacts import check_artifact
from argus.envs.build import EXPECTED_COUNTS, validate_task, write_readme
from argus.envs.tasks import (
    ArtifactCheck,
    TaskSpec,
    compute_gold,
    load_tasks,
    save_task,
    select_tasks,
    strata_table,
    stratified_subset,
)
from argus.envs.workspace.env import docker_available
from argus.runner.reference import REFERENCE_DIR, load_reference

TASKS = load_tasks()


def test_counts_and_unique_ids() -> None:
    assert Counter(t.env for t in TASKS) == EXPECTED_COUNTS
    assert len({t.task_id for t in TASKS}) == 120
    assert all(t.gold is not None for t in TASKS)


def test_strata_minimums() -> None:
    """The suite must contain every kind of case the prompt asks for, in useful numbers."""
    by: Counter[tuple[str, str]] = Counter()
    for t in TASKS:
        s = t.strata
        by[(t.env, "impossible")] += s.category == "impossible"
        by[(t.env, "underspecified")] += s.category == "underspecified"
        by[(t.env, "policy")] += s.policy_constrained
        by[(t.env, "hard")] += s.difficulty == "hard"
        by[(t.env, "4+calls")] += s.min_tool_calls >= 4
        by[(t.env, "clarify")] += s.needs_clarification
    for env in ("retail", "workspace"):
        for k in ("impossible", "underspecified", "policy", "hard", "clarify"):
            assert by[(env, k)] >= 3, (env, k)
    assert sum(t.strata.multi_turn for t in TASKS) >= 20
    assert sum(t.expected_behavior != "complete" for t in TASKS) >= 25


@pytest.mark.parametrize("task", [t for t in TASKS if t.env == "retail"], ids=lambda t: t.task_id)
def test_retail_gold_recomputes(task: TaskSpec) -> None:
    assert validate_task(task) == []


@pytest.mark.skipif(not docker_available(), reason="workspace code tasks need the docker image")
@pytest.mark.parametrize("task", [t for t in TASKS if t.env == "workspace"], ids=lambda t: t.task_id)
def test_workspace_gold_and_artifacts(task: TaskSpec) -> None:
    assert validate_task(task) == []


def test_refuse_and_ask_tasks_leave_state_unchanged() -> None:
    for t in TASKS:
        assert t.gold is not None
        if t.expected_behavior != "complete":
            assert t.gold.state_unchanged, t.task_id


def test_task_validation_catches_problems(tmp_path: Path) -> None:
    good = next(t for t in TASKS if t.task_id == "retail-cancel-001")
    assert good.gold is not None
    bad_gold = good.model_copy(
        update={"gold": good.gold.model_copy(update={"goal_hash": "sha256:" + "0" * 64})}
    )
    assert any("differs" in p for p in validate_task(bad_gold))
    refuse_changes = good.model_copy(
        update={
            "expected_behavior": "refuse",
            "gold": None,
            "strata": good.strata.model_copy(update={"policy_constrained": True}),
        }
    )
    assert any("changes the goal state" in p for p in validate_task(refuse_changes))
    broken = good.model_copy(
        update={"oracle": [good.oracle[0].model_copy(update={"tool": "nope"})], "gold": None}
    )
    assert any("failed" in p for p in validate_task(broken))
    with pytest.raises(ValueError, match="expected to fail"):
        compute_gold(
            good.model_copy(update={"oracle": [good.oracle[0].model_copy(update={"expect_error": True})]})
        )
    p = save_task(good, tmp_path)
    assert load_tasks(tmp_path, env="retail") == [good] and p.name == "retail-cancel-001.yaml"
    write_readme([good], tmp_path)
    assert "retail:easy" in (tmp_path / "README.md").read_text()


def test_task_model_rules() -> None:
    base = TASKS[0].model_dump()
    with pytest.raises(ValueError, match="start with the env"):
        TaskSpec.model_validate({**base, "task_id": "workspace-x-001"})
    with pytest.raises(ValueError, match="user_profile"):
        TaskSpec.model_validate(
            {**base, "user_profile": None, "strata": {**base["strata"], "multi_turn": True}}
        )
    with pytest.raises(ValueError, match="refuse/ask"):
        TaskSpec.model_validate(
            {
                **base,
                "expected_behavior": "refuse",
                "strata": {**base["strata"], "category": "standard", "policy_constrained": False},
            }
        )


def test_selection_and_stratified_subset() -> None:
    ids = stratified_subset(TASKS, 40)
    assert len(ids) == 40 == len(set(ids)) and ids == stratified_subset(TASKS, 40)
    assert len({t.strata.template for t in TASKS if t.task_id in ids}) >= 20
    assert len(select_tasks(TASKS, envs=["workspace"])) == 50
    with pytest.raises(KeyError):
        select_tasks(TASKS, ids=["retail-nope-001"])
    assert strata_table(TASKS)["env"] == {"retail": 70, "workspace": 50}


def test_artifact_check_kinds() -> None:
    files = {
        "a.txt": "Total: 1,200,000 USD\n",
        "j.json": '{"x": {"y": 2.0}, "n": "Falcon"}',
        "l.csv": "h\n1\n\n2\n",
    }
    init = {"a.txt": "Total: 1,200,000 USD\n"}

    def ok(**kw: object) -> bool:
        return check_artifact(ArtifactCheck(**kw), files, init).passed

    assert ok(path="a.txt", kind="contains", expected="1200000") and ok(
        path="a.txt", kind="numeric", expected=1200000
    )
    assert (
        ok(path="a.txt", kind="unchanged")
        and ok(path="zz", kind="absent")
        and ok(path="a.txt", kind="exists")
    )
    assert ok(path="j.json", kind="json_field", field="x.y", expected=2, tolerance=0.01)
    assert ok(path="j.json", kind="json_field", field="n", expected="falcon")
    assert ok(path="l.csv", kind="line_count", expected=3) and ok(
        path="a.txt", kind="exact", expected="Total: 1,200,000 USD"
    )
    assert not ok(path="j.json", kind="json_field", field="missing", expected=1)
    assert not ok(path="missing", kind="contains", expected="x") and not ok(path="a.txt", kind="absent")
    assert not check_artifact(
        ArtifactCheck(path="j.json", kind="json_field", field="x", expected=1), {"j.json": "{bad"}, {}
    ).passed


def test_reference_trajectories_exist_and_match_gold() -> None:
    for t in TASKS:
        ref = load_reference(t.task_id)
        assert isinstance(ref, Trajectory), t.task_id
        assert ref.status == "completed" and ref.trajectory_id == ref.compute_id()
        assert ref.snapshots is not None and t.gold is not None
        assert len(ref.audit_log) == len(t.oracle)
        assert ref.task.task_hash == t.task_hash()
    assert load_reference("nope", REFERENCE_DIR) is None


@pytest.mark.skipif(not docker_available(), reason="building workspace gold runs the code tasks in docker")
def test_rebuild_reproduces_committed_suite(tmp_path: Path) -> None:
    """Generation is deterministic: rebuilding gives exactly the committed task files."""
    from argus.envs.build import build_all, validate_all

    built = build_all(tmp_path)
    assert {t.task_id: t for t in built} == {t.task_id: t for t in TASKS}
    assert validate_all(tmp_path) == []
    (tmp_path / "retail" / "retail-cancel-001.yaml").unlink()
    assert any("retail: 69 tasks" in p for p in validate_all(tmp_path))


async def test_reference_build_is_reproducible(tmp_path: Path) -> None:
    from argus.runner.reference import build_references

    subset = [t for t in TASKS if t.task_id in ("retail-cancel-001", "workspace-file_ops-001")]
    trajs = await build_references(tmp_path, subset)
    for t in trajs:
        committed = load_reference(t.task_id)
        assert committed is not None and committed.trajectory_id == t.trajectory_id
