"""Build reference trajectories for every task by running the oracle agent through the normal episode runner.

Why this module exists: Phase 3 compares agents against references (step efficiency, tool-call matching),
and Phase 5 uses them as known-good items. They are committed under ``data/reference/`` and are fully
deterministic apart from volatile fields (timestamps, span IDs), which the content hash ignores, so rebuilding
gives the same ``trajectory_id`` for each task.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from argus.core.config import AgentConfig, ModelRef
from argus.core.trajectory import Trajectory
from argus.envs.tasks import REPO_ROOT, TaskSpec, load_tasks
from argus.runner.episode import Episode, run_episode
from argus.runner.run import make_gateway
from argus.tracing.setup import configure_tracing

REFERENCE_DIR = REPO_ROOT / "data" / "reference"
REFERENCE_RUN_ID = "reference"
ORACLE = AgentConfig(
    architecture="oracle", backbone=ModelRef(provider="fake", model="oracle", role="agent_backbone")
)


async def build_references(
    out_dir: Path = REFERENCE_DIR, tasks: list[TaskSpec] | None = None
) -> list[Trajectory]:
    tasks = tasks if tasks is not None else load_tasks()
    out_dir.mkdir(parents=True, exist_ok=True)
    tracing = configure_tracing("argus-reference", bucketed=True)
    with tempfile.TemporaryDirectory() as state:
        gw = make_gateway(
            Path(state), REPO_ROOT / "configs" / "providers.yaml", tracing, tasks, REFERENCE_RUN_ID
        )
        out: list[Trajectory] = []
        for t in tasks:
            res = await run_episode(
                Episode(task=t, agent=ORACLE, seed=0), gw, tracing, run_id=REFERENCE_RUN_ID
            )
            traj = res.trajectory
            if traj.status != "completed":
                raise ValueError(f"{t.task_id}: oracle episode ended with {traj.status}: {res.error}")
            (out_dir / f"{t.task_id}.json").write_text(traj.model_dump_json(indent=1), encoding="utf-8")
            out.append(traj)
    tracing.shutdown()
    return out


def load_reference(task_id: str, ref_dir: Path = REFERENCE_DIR) -> Trajectory | None:
    p = ref_dir / f"{task_id}.json"
    return Trajectory.model_validate_json(p.read_text(encoding="utf-8")) if p.exists() else None
