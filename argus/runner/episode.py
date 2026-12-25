"""Run one episode (one agent on one task with one seed) and assemble its ``Trajectory``.

Why this module exists: this is where the three evidence channels meet, and where they must stay separate:
- channel 1 (the agent's trace) is built from this episode's spans only (``BucketSpanExporter.pop``);
- channel 2 (audit log) and channel 3 (before/after snapshots and diff) are read from the environment object,
  which the agent never sees (it only has an MCP client).

Failures are part of the data, not crashes: running out of steps, quota or budget gives a trajectory with the
matching status. ``quota_exhausted`` and ``budget_exceeded`` episodes are *paused* work, not agent failures;
the run queue retries them later and they are never scored (ADR-0009).
"""

from __future__ import annotations

from dataclasses import dataclass

from langgraph.errors import GraphRecursionError
from mcp import Client

from argus.agents.base import Agent, AgentContext, Conversation, MaxStepsReached, ToolBox
from argus.agents.oracle import OracleAgent
from argus.agents.plan_execute import PlanExecuteAgent
from argus.agents.prompts import PROMPT_VERSION, prompt_hash
from argus.agents.react import ReactAgent
from argus.agents.supervisor import SupervisorAgent
from argus.core.config import AgentConfig, ModelRef
from argus.core.trajectory import AgentSpec, EnvSpec, Snapshots, TaskRef, Trajectory, TrajectoryStatus
from argus.envs.faults import FaultInjector, FaultPlan
from argus.envs.tasks import TaskSpec, close_env, make_env
from argus.gateway.client import Gateway
from argus.gateway.errors import BudgetExceeded, CacheMiss, GatewayError, ProviderError, QuotaExhausted
from argus.tracing.adapter import spans_to_trajectory
from argus.tracing.instrument import AgentTracer
from argus.tracing.setup import TracingHandle

AGENTS: dict[str, type] = {
    "react": ReactAgent,
    "plan_execute": PlanExecuteAgent,
    "supervisor": SupervisorAgent,
    "oracle": OracleAgent,
}
TASK_SUITE_VERSION = "1"


@dataclass(frozen=True)
class Episode:
    task: TaskSpec
    agent: AgentConfig
    seed: int
    trial_index: int = 0
    max_steps: int = 30
    user_sim: ModelRef | None = None
    faults: FaultPlan | None = None


@dataclass
class EpisodeResult:
    trajectory: Trajectory
    error: str | None = None


async def run_episode(ep: Episode, gateway: Gateway, tracing: TracingHandle, *, run_id: str) -> EpisodeResult:
    if tracing.buckets is None:
        raise ValueError("run_episode needs tracing configured with bucketed=True")
    agent: Agent = AGENTS[ep.agent.architecture]()
    env = make_env(ep.task)
    if ep.faults is not None:
        env.faults = FaultInjector(ep.faults, f"{ep.task.task_id}|{ep.seed}|{ep.trial_index}")
    tracer = AgentTracer(tracing.tracer)
    status: TrajectoryStatus = "completed"
    error: str | None = None
    trace_id = ""
    try:
        before_state, before_snap = env.state(), env.snapshot()
        async with Client(env.mcp_server()) as client:
            toolbox = ToolBox(client, tracer)
            conv = Conversation(ep.task, gateway, ep.user_sim, ep.seed, tracer)
            ctx = AgentContext(
                task=ep.task,
                gateway=gateway,
                backbone=ep.agent.backbone,
                toolbox=toolbox,
                tracer=tracer,
                conversation=conv,
                seed=ep.seed,
                max_steps=ep.max_steps,
            )
            with tracer.invoke_agent(
                ep.agent.architecture,
                provider=ep.agent.backbone.provider,
                model=ep.agent.backbone.model,
                workflow=ep.agent.architecture in ("plan_execute", "supervisor"),
                agent_version=PROMPT_VERSION,
                run_id=run_id,
                task_id=ep.task.task_id,
                conversation_id=f"{ep.task.task_id}/{ep.seed}",
            ) as root:
                trace_id = format(root.get_span_context().trace_id, "032x")
                try:
                    await agent.run(ctx)
                except (MaxStepsReached, GraphRecursionError) as e:
                    status, error = "max_steps", str(e)[:300]
                except QuotaExhausted as e:
                    status, error = "quota_exhausted", str(e)[:300]
                except BudgetExceeded as e:
                    status, error = "budget_exceeded", str(e)[:300]
                except (ProviderError, CacheMiss, GatewayError, ValueError) as e:
                    status, error = "error", f"{type(e).__name__}: {e}"[:300]
        after_state, after_snap = env.state(), env.snapshot()
        snapshots = Snapshots(before=before_snap, after=after_snap, diff=env.diff(before_state, after_state))
        audit = list(env.audit)
    finally:
        close_env(env)
    spans = tracing.buckets.pop(trace_id)
    traj = spans_to_trajectory(
        spans,
        run_id=run_id,
        task=TaskRef(task_id=ep.task.task_id, instruction=ep.task.instruction, task_hash=ep.task.task_hash()),
        agent=AgentSpec(
            architecture=ep.agent.architecture,
            backbone_provider=ep.agent.backbone.provider,
            backbone_model=ep.agent.backbone.model,
            agent_version=PROMPT_VERSION,
            prompt_hash=prompt_hash(ep.agent.architecture),
        ),
        env=EnvSpec(env_name=env.name, env_version=env.version, task_suite_version=TASK_SUITE_VERSION),
        trial_index=ep.trial_index,
        seed=ep.seed,
        audit_log=audit,
        snapshots=snapshots,
        status=status,
    )
    return EpisodeResult(trajectory=traj, error=error)
