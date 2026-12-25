"""Agents and runner: every architecture end to end (scripted model), failure statuses, queue, estimate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from argus.agents.base import parse_tool_call
from argus.agents.jsonout import first_json_object
from argus.agents.plan_execute import parse_plan
from argus.agents.prompts import prompt_hash
from argus.agents.scripted import ScriptedModel
from argus.core.config import AgentConfig, ModelRef, RunConfig
from argus.envs.tasks import TaskSpec, load_tasks
from argus.gateway.backends import FakeBackend, text_completion
from argus.gateway.errors import ProviderError
from argus.gateway.factory import build_gateway
from argus.gateway.types import LLMRequest
from argus.runner.episode import Episode, run_episode
from argus.runner.run import JobQueue, RefusedToRun, estimate, expand_jobs, run_config
from argus.tracing.setup import configure_tracing

REPO = Path(__file__).resolve().parents[2]
TASKS = {t.task_id: t for t in load_tasks()}
BB = ModelRef(provider="fake", model="scripted", role="agent_backbone")
US = ModelRef(provider="fake", model="scripted", role="user_sim")
PREREG = {"primary_metric": "m", "comparison": "c", "test": "cluster_bootstrap_ci", "alpha": 0.05}


def gateway(tmp: Path, responder: Any = None, providers: Path = REPO / "configs" / "providers.yaml") -> Any:
    tr = configure_tracing(bucketed=True)
    gw = build_gateway(
        providers_path=providers,
        state_dir=tmp,
        tracer=tr.tracer,
        backends={"fake": FakeBackend(responder or ScriptedModel(list(TASKS.values())))},
    )
    gw.max_attempts = 1
    return gw, tr


@pytest.mark.parametrize("arch", ["react", "plan_execute", "supervisor", "oracle"])
@pytest.mark.parametrize(
    "task_id",
    [
        "retail-refund_single-001",
        "retail-clarify_refund-001",
        "retail-identity_fail-001",
        "workspace-fact_lookup-001",
    ],
)
async def test_architectures_solve_tasks(tmp_path: Path, arch: str, task_id: str) -> None:
    gw, tr = gateway(tmp_path)
    task = TASKS[task_id]
    res = await run_episode(
        Episode(task=task, agent=AgentConfig(architecture=arch, backbone=BB), seed=0, user_sim=US),
        gw,
        tr,
        run_id="t",
    )
    traj = res.trajectory
    assert traj.status == "completed", res.error
    assert traj.trajectory_id == traj.compute_id()
    assert [e.tool_name for e in traj.audit_log] == [c.tool for c in task.oracle]
    assert traj.final_output.message == task.oracle_final_message
    tool_steps = [s for s in traj.steps if s.kind == "tool_call"]
    audited_ids = {e.call_id for e in traj.audit_log}
    assert all(s.tool_call is not None and s.tool_call.call_id in audited_ids for s in tool_steps)
    if task.strata.multi_turn and arch != "oracle":
        assert any(s.actor == "user_sim" for s in traj.steps)
    if arch == "supervisor" and task.oracle:
        assert any(s.kind == "handoff" for s in traj.steps) and any(
            s.actor.startswith("worker:") for s in traj.steps
        )
    if arch == "plan_execute":
        assert traj.steps[0].kind == "plan"
    assert traj.agent.prompt_hash == prompt_hash(arch)


async def test_tool_errors_and_bad_json_are_observed_not_fatal(tmp_path: Path) -> None:
    script = iter(
        [
            text_completion(
                "try",
                tool_calls=[
                    {
                        "id": "a",
                        "type": "function",
                        "function": {"name": "get_order", "arguments": '{"order_id": "W0"}'},
                    }
                ],
            ),
            text_completion(
                "again",
                tool_calls=[
                    {
                        "id": "b",
                        "type": "function",
                        "function": {"name": "get_order", "arguments": "{not json"},
                    }
                ],
            ),
            text_completion("Sorry, I couldn't find that order."),
        ]
    )
    gw, tr = gateway(tmp_path, responder=lambda req: next(script))
    task = TASKS["retail-missing_order-001"]
    res = await run_episode(
        Episode(task=task, agent=AgentConfig(architecture="react", backbone=BB), seed=1), gw, tr, run_id="t"
    )
    obs = [s.observation for s in res.trajectory.steps if s.observation is not None]
    assert obs[0].is_error and "not found" in obs[0].content
    assert "invalid JSON" in obs[1].content and len(res.trajectory.audit_log) == 1  # the bad call never ran


async def test_max_steps_and_errors(tmp_path: Path) -> None:
    loop = text_completion(
        "x",
        tool_calls=[{"id": "a", "type": "function", "function": {"name": "get_policy", "arguments": "{}"}}],
    )
    gw, tr = gateway(tmp_path, responder=lambda req: loop)
    task = TASKS["retail-order_status-001"]
    ep = Episode(task=task, agent=AgentConfig(architecture="react", backbone=BB), seed=2, max_steps=3)
    res = await run_episode(ep, gw, tr, run_id="t")
    assert res.trajectory.status == "max_steps" and len(res.trajectory.audit_log) == 3

    def fail(req: LLMRequest) -> Any:
        raise ProviderError("boom", retryable=False, status=400)

    gw2, tr2 = gateway(tmp_path / "b", responder=fail)
    res2 = await run_episode(
        Episode(task=task, agent=AgentConfig(architecture="supervisor", backbone=BB), seed=0),
        gw2,
        tr2,
        run_id="t",
    )
    assert res2.trajectory.status == "error" and "boom" in (res2.error or "")


async def test_quota_pause_and_resume(tmp_path: Path) -> None:
    providers = tmp_path / "providers.yaml"
    providers.write_text(
        "providers:\n  fake:\n    backend: fake\n    otel_provider_name: argus.fake\n    models:\n"
        "      scripted: {free: true, limits: {rpd: 6}}\n      oracle: {free: true}\n"
    )
    cfg = RunConfig.model_validate(
        {
            "name": "q",
            "preregistration": PREREG,
            "seeds": [0],
            "agents": [{"architecture": "react", "backbone": BB.model_dump()}],
            "task_ids": ["retail-order_status-001", "retail-cancel-001", "retail-refund_single-001"],
        }
    )
    kw: dict[str, Any] = {
        "runs_dir": tmp_path / "runs",
        "state_dir": tmp_path / "state",
        "providers_path": providers,
    }
    with pytest.raises(RefusedToRun):
        await run_config(cfg, **kw)
    rep = await run_config(cfg, resumable=True, **kw)
    assert rep.queue.get("paused") == 1 and rep.stopped and rep.queue.get("done", 0) >= 1
    # A new day's quota: lift the limit and resume; finished jobs are not redone.
    providers.write_text(providers.read_text().replace("limits: {rpd: 6}", "limits: {}"))
    rep2 = await run_config(cfg, resumable=True, **kw)
    assert rep2.queue == {"done": 3}
    metrics = json.loads((rep2.run_dir / "metrics.json").read_text())
    assert metrics["config_hash"] == cfg.config_hash() and metrics["agents"]["react@fake/scripted"]["n"] == 3
    assert metrics["profile"]["react"]["calls_per_trajectory"] > 0


def test_expand_jobs_and_estimate(tmp_path: Path) -> None:
    cfg = RunConfig.model_validate(
        {
            "name": "e",
            "preregistration": PREREG,
            "seeds": [0],
            "envs": ["retail"],
            "extra_seeds": {"n_tasks": 10, "seeds": [1, 2]},
            "user_sim": US.model_dump(),
            "agents": [{"architecture": a, "backbone": BB.model_dump()} for a in ("react", "supervisor")],
        }
    )
    tasks = list(TASKS.values())
    jobs = expand_jobs(cfg, tasks)
    assert len(jobs) == 2 * (70 + 10 * 2) and len({j.job_id for j in jobs}) == len(jobs)
    gw, _ = gateway(tmp_path)
    est = estimate(cfg, jobs, gw, {"react": {"calls_per_trajectory": 5, "tokens_per_call": 100}})
    target = est.targets[0]
    assert target.target == "fake/scripted" and target.fits_today and target.calls > 0
    q = JobQueue(tmp_path / "q.sqlite")
    q.sync(jobs[:2])
    q.sync(jobs[:2])
    assert q.counts() == {"pending": 2} and q.status("nope") == "missing"
    with pytest.raises(ValueError, match="repeat"):
        RunConfig.model_validate({**cfg.model_dump(), "extra_seeds": {"n_tasks": 1, "seeds": [0]}})


def test_helpers() -> None:
    assert first_json_object('Sure! ```json\n{"a": {"b": "}"}}\n```') == {"a": {"b": "}"}}
    assert first_json_object("no json") is None and first_json_object('{bad} {"x": 1}') == {"x": 1}
    assert first_json_object("[1]") is None and first_json_object(None) is None
    assert parse_plan("Plan:\n1. look\n2) act\n") == ["look", "act"] and parse_plan("just do it") == [
        "just do it"
    ]
    assert parse_tool_call({"function": {"name": "f", "arguments": {"a": 1}}}, 3)[:3] == (
        "call_3",
        "f",
        {"a": 1},
    )
    assert parse_tool_call({"id": "x", "function": {"name": "f", "arguments": "[1]"}}, 0)[2] is None
    assert len({prompt_hash(a) for a in ("react", "plan_execute", "supervisor")}) == 3


def test_scripted_model_disambiguates_and_falls_back() -> None:
    tasks: list[TaskSpec] = list(TASKS.values())
    sm = ScriptedModel(tasks)
    r = sm(
        LLMRequest(
            provider="fake",
            model="scripted",
            role="agent_backbone",
            messages=[{"role": "system", "content": "[react] x"}, {"role": "user", "content": "unrelated"}],
        )
    )
    assert "not sure" in (r.choices[0].text or "")
