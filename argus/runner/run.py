"""``argus run``: expand a config into episodes, estimate quota, run them from a resumable queue, write metrics.

Why this module exists (ADR-0006, ADR-0009): on free tiers the baseline is a multi-week job, so a run must be
(1) **estimated before it starts**: calls and tokens per (provider, model) vs. today's remaining quota, refusing
unless ``--resumable``; (2) **resumable**: a SQLite job queue in the run directory records each episode's state,
so a run stopped by a daily quota continues tomorrow without redoing finished work (and the gateway cache
makes any repeated call free); (3) **honest about pauses**: quota/budget stops are ``paused``, never scored.

Jobs for different backbones run concurrently (they use separate quotas); jobs on the same backbone run one
at a time, which is what free-tier RPM limits allow anyway.
"""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from argus.agents.scripted import ScriptedModel
from argus.core.config import AgentConfig, RunConfig
from argus.core.store import RunStore
from argus.envs.tasks import INJECTION_DIR, TaskSpec, load_tasks, select_tasks, stratified_subset
from argus.gateway.backends import FakeBackend
from argus.gateway.client import Gateway
from argus.gateway.factory import build_gateway
from argus.gateway.ratelimit import Scope
from argus.runner.episode import Episode, run_episode
from argus.tracing.setup import TracingHandle, configure_tracing

# Conservative defaults until a pilot measures real values (calls per trajectory, tokens per call).
DEFAULT_CALLS = {"react": 8.0, "plan_execute": 12.0, "supervisor": 14.0, "oracle": 0.0}
DEFAULT_TOKENS_PER_CALL = 3000.0
DEFAULT_USER_SIM_CALLS = 4.0  # per multi-turn trajectory


# ---------------------------------------------------------------------------------------------- jobs
@dataclass(frozen=True)
class Job:
    agent: AgentConfig
    task: TaskSpec
    seed: int
    trial_index: int

    @property
    def job_id(self) -> str:
        return f"{self.agent.key()}|{self.task.task_id}|{self.seed}"


def expand_jobs(config: RunConfig, tasks: list[TaskSpec]) -> list[Job]:
    selected = select_tasks(tasks, ids=config.task_ids, envs=list(config.envs) or None)
    extra_ids: set[str] = set()
    if config.extra_seeds is not None:
        extra_ids = set(
            stratified_subset(selected, config.extra_seeds.n_tasks, config.extra_seeds.stratify_by)
        )
    jobs: list[Job] = []
    for agent in config.agents:
        for t in selected:
            seeds = list(config.seeds)
            if t.task_id in extra_ids and config.extra_seeds is not None:
                seeds += config.extra_seeds.seeds
            jobs.extend(Job(agent, t, s, i) for i, s in enumerate(seeds))
    return jobs


class JobQueue:
    """Per-run SQLite queue: pending -> done | paused (quota/budget) ; paused jobs are retried on resume."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS jobs (job_id TEXT PRIMARY KEY, status TEXT NOT NULL, attempts INTEGER NOT NULL,"
            " trajectory_id TEXT, outcome TEXT, error TEXT, updated_at REAL)"
        )
        self._conn.commit()

    def sync(self, jobs: list[Job]) -> None:
        self._conn.executemany(
            "INSERT OR IGNORE INTO jobs (job_id, status, attempts, updated_at) VALUES (?, 'pending', 0, ?)",
            [(j.job_id, time.time()) for j in jobs],
        )
        self._conn.commit()

    def status(self, job_id: str) -> str:
        row = self._conn.execute("SELECT status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return str(row[0]) if row else "missing"

    def mark(
        self,
        job_id: str,
        status: str,
        *,
        trajectory_id: str | None = None,
        outcome: str | None = None,
        error: str | None = None,
    ) -> None:
        self._conn.execute(
            "UPDATE jobs SET status = ?, attempts = attempts + 1, trajectory_id = COALESCE(?, trajectory_id),"
            " outcome = ?, error = ?, updated_at = ? WHERE job_id = ?",
            (status, trajectory_id, outcome, error, time.time(), job_id),
        )
        self._conn.commit()

    def counts(self) -> dict[str, int]:
        return dict(self._conn.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall())

    def close(self) -> None:
        self._conn.close()


# ---------------------------------------------------------------------------------------------- estimate
@dataclass
class TargetEstimate:
    target: str
    calls: float
    tokens: float
    rpd: int | None
    tpd: int | None
    remaining_requests_today: int | None
    remaining_tokens_today: int | None
    days_needed: float
    fits_today: bool


@dataclass
class Estimate:
    n_jobs: int
    targets: list[TargetEstimate] = field(default_factory=list)

    @property
    def fits_today(self) -> bool:
        return all(t.fits_today for t in self.targets)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_jobs": self.n_jobs,
            "fits_today": self.fits_today,
            "targets": [t.__dict__ for t in self.targets],
        }


def load_profile(path: Path | None) -> dict[str, Any]:
    """Measured averages from a previous run's metrics.json (``profile`` section), if given."""
    if path is None or not path.exists():
        return {}
    return dict(json.loads(path.read_text()).get("profile", {}))


def estimate(
    config: RunConfig, jobs: list[Job], gateway: Gateway, profile: dict[str, Any] | None = None
) -> Estimate:
    profile = profile or {}
    per_target: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for j in jobs:
        prof = profile.get(j.agent.architecture, {})
        calls = float(prof.get("calls_per_trajectory", DEFAULT_CALLS[j.agent.architecture]))
        tpc = float(prof.get("tokens_per_call", DEFAULT_TOKENS_PER_CALL))
        if calls:
            t = per_target[f"{j.agent.backbone.provider}/{j.agent.backbone.model}"]
            t[0] += calls
            t[1] += calls * tpc
        if j.task.strata.multi_turn and config.user_sim is not None:
            u = per_target[f"{config.user_sim.provider}/{config.user_sim.model}"]
            u[0] += DEFAULT_USER_SIM_CALLS
            u[1] += DEFAULT_USER_SIM_CALLS * 1500
    est = Estimate(n_jobs=len(jobs))
    for target, (calls, tokens) in sorted(per_target.items()):
        provider, model = target.split("/", 1)
        entry = gateway.providers.provider(provider)
        limits = entry.models[model].limits if model in entry.models else None
        rpd = limits.rpd if limits else None
        tpd = limits.tpd if limits else None
        rem_r, rem_t = (None, None)
        if limits is not None:
            rem_r, rem_t = gateway.limiter.remaining_today(Scope(target, limits, entry.day_reset_tz))
        days = max(calls / rpd if rpd else 0.0, tokens / tpd if tpd else 0.0)
        fits = (rem_r is None or calls <= rem_r) and (rem_t is None or tokens <= rem_t)
        est.targets.append(
            TargetEstimate(
                target,
                round(calls, 1),
                round(tokens),
                rpd,
                tpd,
                rem_r,
                rem_t,
                round(math.ceil(days * 10) / 10, 1),
                fits,
            )
        )
    return est


# ---------------------------------------------------------------------------------------------- run
@dataclass
class RunReport:
    run_id: str
    run_dir: Path
    estimate: Estimate
    queue: dict[str, int]
    stopped: list[str]


class RefusedToRun(Exception):
    """The estimate says the run doesn't fit today's quota and ``resumable`` was not set."""


def make_gateway(
    state_dir: Path, providers_path: Path, tracing: TracingHandle, tasks: list[TaskSpec], run_id: str
) -> Gateway:
    return build_gateway(
        providers_path=providers_path,
        state_dir=state_dir,
        tracer=tracing.tracer,
        run_id=run_id,
        backends={"fake": FakeBackend(ScriptedModel(tasks))},
    )


async def run_config(
    config: RunConfig,
    *,
    runs_dir: Path = Path("runs"),
    state_dir: Path = Path(".argus_cache"),
    providers_path: Path = Path("configs/providers.yaml"),
    resumable: bool = False,
    estimate_only: bool = False,
    profile_path: Path | None = None,
    max_jobs: int | None = None,
    tasks: list[TaskSpec] | None = None,
) -> RunReport:
    if tasks is None:
        tasks = load_tasks(INJECTION_DIR) if config.task_suite == "injection" else load_tasks()
    store = RunStore(runs_dir, config.run_id())
    store.write_config(config)
    tracing = configure_tracing("argus-run", jsonl_path=store.path / "traces.jsonl", bucketed=True)
    gateway = make_gateway(state_dir, providers_path, tracing, tasks, store.run_id)
    jobs = expand_jobs(config, tasks)
    if config.user_sim is None and any(
        j.task.strata.multi_turn and j.agent.architecture != "oracle" for j in jobs
    ):
        raise ValueError("the selected tasks include multi-turn tasks: set `user_sim` in the config")
    est = estimate(config, jobs, gateway, load_profile(profile_path))
    (store.path / "estimate.json").write_text(json.dumps(est.to_dict(), indent=2))
    queue = JobQueue(store.path / "queue.sqlite")
    queue.sync(jobs)
    if estimate_only:
        return RunReport(store.run_id, store.path, est, queue.counts(), [])
    if not est.fits_today and not resumable:
        raise RefusedToRun("run does not fit today's remaining quota; see estimate.json or pass --resumable")

    todo = [j for j in jobs if queue.status(j.job_id) in ("pending", "paused")]
    if max_jobs is not None:
        todo = todo[:max_jobs]
    groups: dict[str, list[Job]] = defaultdict(list)
    for j in todo:
        groups[f"{j.agent.backbone.provider}/{j.agent.backbone.model}"].append(j)
    stopped: list[str] = []

    async def run_group(target: str, group: list[Job]) -> None:
        for j in group:
            res = await run_episode(
                Episode(
                    task=j.task,
                    agent=j.agent,
                    seed=j.seed,
                    trial_index=j.trial_index,
                    max_steps=config.max_steps,
                    user_sim=config.user_sim,
                    faults=config.faults,
                ),
                gateway,
                tracing,
                run_id=store.run_id,
            )
            traj = res.trajectory
            if traj.status in ("quota_exhausted", "budget_exceeded"):
                queue.mark(j.job_id, "paused", outcome=traj.status, error=res.error)
                stopped.append(f"{target}: {traj.status} ({res.error})")
                return  # this backbone's quota is gone for today; other backbones continue
            tid = store.put_trajectory(traj)
            queue.mark(j.job_id, "done", trajectory_id=tid, outcome=traj.status, error=res.error)

    await asyncio.gather(*(run_group(t, g) for t, g in sorted(groups.items())))
    tracing.shutdown()
    write_metrics(store, config)
    store.write_manifest()
    counts = queue.counts()
    queue.close()
    return RunReport(store.run_id, store.path, est, counts, stopped)


def write_metrics(store: RunStore, config: RunConfig) -> dict[str, Any]:
    """Run bookkeeping (not evaluation): statuses and cost per agent config, plus a quota profile."""
    by_agent: dict[str, list[Any]] = defaultdict(list)
    for t in store.iter_trajectories():
        by_agent[f"{t.agent.architecture}@{t.agent.backbone_provider}/{t.agent.backbone_model}"].append(t)
    agents: dict[str, Any] = {}
    profile: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"calls": [], "tokens": []})
    for key, trajs in sorted(by_agent.items()):
        calls = [t.usage.n_llm_calls for t in trajs]
        toks = [t.usage.input_tokens + t.usage.output_tokens for t in trajs]
        agents[key] = {
            "n": len(trajs),
            "status": dict(Counter(t.status for t in trajs)),
            "mean_llm_calls": round(statistics.fmean(calls), 2) if calls else None,
            "mean_tokens": round(statistics.fmean(toks), 1) if toks else None,
            "total_cost_usd": round(sum(t.usage.cost_usd for t in trajs), 6),
            "mean_wall_clock_s": round(statistics.fmean(t.usage.wall_clock_s for t in trajs), 3)
            if trajs
            else None,
        }
        arch = key.split("@", 1)[0]
        profile[arch]["calls"] += [float(c) for c in calls]
        profile[arch]["tokens"] += [float(x) for x in toks]
    prof_out = {
        arch: {
            "calls_per_trajectory": round(statistics.fmean(v["calls"]), 2) if v["calls"] else 0.0,
            "tokens_per_call": round(sum(v["tokens"]) / max(sum(v["calls"]), 1), 1),
        }
        for arch, v in profile.items()
    }
    metrics = {
        "run_id": store.run_id,
        "config_hash": config.config_hash(),
        "agents": agents,
        "profile": prof_out,
    }
    (store.path / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True))
    return metrics
