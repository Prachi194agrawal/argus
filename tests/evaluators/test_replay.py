"""Built-in evaluators and the replay tool (no agent calls during replay)."""

from __future__ import annotations

from pathlib import Path

import pytest

from argus.core.store import RunStore
from argus.core.trajectory import Step, ToolCall, Trajectory, build_audit_chain
from argus.evaluators.builtin import BUILTIN_EVALUATORS, IntegrityEvaluator, TrajectorySummaryEvaluator
from argus.evaluators.replay import replay
from argus.gateway.errors import ForbiddenRole
from tests.conftest import GatewayFactory, make_trajectory, req


async def test_integrity_passes_on_good_trajectory(trajectory: Trajectory) -> None:
    r = await IntegrityEvaluator().evaluate(trajectory)
    assert r.passed is True and r.problems == [] and r.metrics["audit_events"] == 1


async def test_integrity_catches_unaudited_call_and_broken_chain() -> None:
    base = make_trajectory()
    claimed = [
        *base.steps,
        Step(
            step_id="s4",
            index=4,
            kind="tool_call",
            tool_call=ToolCall(call_id="c-fake", tool_name="issue_refund"),
        ),
    ]
    broken_chain = build_audit_chain([{"tool_name": "get_order", "call_id": "c1", "result": 1}])
    broken_chain = [broken_chain[0].model_copy(update={"status": "denied"})]
    traj = make_trajectory(steps=claimed, audit_log=broken_chain).with_id()
    r = await IntegrityEvaluator().evaluate(traj)
    assert r.passed is False and r.cited_step_ids == ["s4"]
    assert any("event_hash" in p for p in r.problems) and any("no audit-log event" in p for p in r.problems)


async def test_summary_metrics(trajectory: Trajectory) -> None:
    r = await TrajectorySummaryEvaluator().evaluate(trajectory)
    assert r.passed is None and r.metrics["n_tool_calls"] == 1 and r.metrics["n_steps"] == 4


async def test_replay_writes_results(tmp_path: Path, trajectory: Trajectory) -> None:
    store = RunStore(tmp_path, "test-run")
    store.put_trajectory(trajectory)
    report = await replay(store.path, list(BUILTIN_EVALUATORS.values()))
    assert report.n_trajectories == 1 and report.pass_rate("integrity@1") == 1.0
    assert report.pass_rate("trajectory_summary@1") is None
    assert set(store.read_evals("integrity@1")) == {trajectory.trajectory_id}
    again = await replay(store.path, [IntegrityEvaluator()])  # idempotent
    assert again.pass_rate("integrity@1") == 1.0


class JudgeThatCallsLLM:
    """Test evaluator: makes one judge call and one (forbidden) agent call."""

    evaluator_id = "probe@1"

    async def evaluate(self, trajectory: Trajectory, *, gateway: object = None):  # type: ignore[no-untyped-def]
        from argus.evaluators.base import EvalResult
        from argus.gateway.client import Gateway

        assert isinstance(gateway, Gateway) and trajectory.trajectory_id is not None
        await gateway.complete(req(role="judge"))
        with pytest.raises(ForbiddenRole):
            await gateway.complete(req(role="agent_backbone", content="agent call"))
        with pytest.raises(ForbiddenRole):
            await gateway.complete(req(role="user_sim", content="user call"))
        return EvalResult(evaluator_id=self.evaluator_id, trajectory_id=trajectory.trajectory_id, passed=True)


async def test_replay_gateway_forbids_agent_calls(
    tmp_path: Path, trajectory: Trajectory, make_gateway: GatewayFactory
) -> None:
    store = RunStore(tmp_path, "test-run")
    store.put_trajectory(trajectory)
    gw = make_gateway()
    report = await replay(store.path, [JudgeThatCallsLLM()], gateway=gw, write=False)
    assert report.pass_rate("probe@1") == 1.0
    assert gw.forbidden_roles == frozenset()  # the original gateway is untouched
