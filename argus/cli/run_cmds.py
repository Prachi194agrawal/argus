"""CLI commands for tasks, reference trajectories and runs (``argus tasks ...``, ``argus reference build``,
``argus run``).

Why this module exists: keeps ``argus/cli/main.py`` small; each command is a thin wrapper over a library
function, so everything is testable without the CLI. Results go to stdout as JSON, diagnostics to stderr.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer

tasks_app = typer.Typer(help="Task suite: build, validate, stats.", no_args_is_help=True)
reference_app = typer.Typer(help="Reference trajectories (oracle runs).", no_args_is_help=True)


@tasks_app.command("build")
def tasks_build() -> None:
    """Regenerate data/tasks from the templates (runs every oracle; fails if any task is invalid)."""
    from argus.envs.build import build_all

    tasks = build_all()
    typer.echo(json.dumps({"built": len(tasks)}))


@tasks_app.command("validate")
def tasks_validate() -> None:
    """Re-check every committed task: gold recomputes, refuse/ask leave state unchanged, oracles pass checks."""
    from argus.envs.build import validate_all

    problems = validate_all()
    typer.echo(json.dumps({"problems": problems}, indent=2))
    if problems:
        raise typer.Exit(1)


@tasks_app.command("stats")
def tasks_stats() -> None:
    """Stratification counts of the committed task suite."""
    from argus.envs.tasks import load_tasks, strata_table

    typer.echo(json.dumps(strata_table(load_tasks()), indent=2))


@reference_app.command("build")
def reference_build(out_dir: Annotated[Path | None, typer.Option()] = None) -> None:
    """Run the oracle agent on every task and write data/reference/<task_id>.json."""
    from argus.runner.reference import REFERENCE_DIR, build_references

    trajs = asyncio.run(build_references(out_dir or REFERENCE_DIR))
    typer.echo(json.dumps({"written": len(trajs)}))


def run_cmd(
    config: Annotated[Path, typer.Argument(help="Experiment YAML, e.g. configs/exp_baseline.yaml")],
    runs_dir: Annotated[Path, typer.Option()] = Path("runs"),
    state_dir: Annotated[Path, typer.Option(help="Gateway cache / ledger / quota state")] = Path(
        ".argus_cache"
    ),
    providers: Annotated[Path, typer.Option()] = Path("configs/providers.yaml"),
    resumable: Annotated[bool, typer.Option(help="Allow a run that needs more than today's quota")] = False,
    estimate_only: Annotated[bool, typer.Option(help="Only print the quota estimate")] = False,
    profile: Annotated[
        Path | None, typer.Option(help="metrics.json of a pilot run, for the estimate")
    ] = None,
    max_jobs: Annotated[int | None, typer.Option(help="Run at most this many pending jobs now")] = None,
) -> None:
    """Run (or resume) an experiment: agents x tasks x seeds, from a resumable queue."""
    from argus.core.config import RunConfig
    from argus.gateway.factory import load_dotenv
    from argus.runner.run import RefusedToRun, run_config

    load_dotenv()
    cfg = RunConfig.from_yaml(config)
    try:
        rep = asyncio.run(
            run_config(
                cfg,
                runs_dir=runs_dir,
                state_dir=state_dir,
                providers_path=providers,
                resumable=resumable,
                estimate_only=estimate_only,
                profile_path=profile,
                max_jobs=max_jobs,
            )
        )
    except RefusedToRun as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(3) from e
    typer.echo(
        json.dumps(
            {
                "run_id": rep.run_id,
                "run_dir": str(rep.run_dir),
                "queue": rep.queue,
                "stopped": rep.stopped,
                "estimate": rep.estimate.to_dict(),
            },
            indent=2,
        )
    )
