"""CLI for Phase 6: ``argus power`` (design power by simulation) and ``argus irt`` (2PL fit + Argus-Lite subset).

Why this module exists: thin wrappers; the statistics live in ``argus.stats``.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Annotated

import typer


def power_cmd(
    p_a: Annotated[float, typer.Option(help="Baseline success rate")] = 0.5,
    effect: Annotated[float, typer.Option(help="Improvement on the probability scale")] = 0.1,
    n_tasks: Annotated[int, typer.Option()] = 120,
    seeds: Annotated[int, typer.Option()] = 1,
    task_sd: Annotated[float, typer.Option(help="Task heterogeneity (logit SD)")] = 1.5,
    alpha: Annotated[float, typer.Option()] = 0.05,
    reps: Annotated[int, typer.Option()] = 2000,
) -> None:
    """Power of the paired per-task design to detect EFFECT, plus the minimum detectable effect at 80% power."""
    from argus.stats.power import min_detectable_effect, simulate_power

    res: dict[str, float | None] = dict(
        simulate_power(p_a, effect, n_tasks, seeds, task_sd=task_sd, alpha=alpha, reps=reps)
    )
    res["mde_80"] = min_detectable_effect(
        p_a, n_tasks, seeds, task_sd=task_sd, alpha=alpha, reps=max(400, reps // 4)
    )
    typer.echo(json.dumps(res, indent=2))


def irt_cmd(
    run_dirs: Annotated[list[Path], typer.Argument(help="Runs with outcome@2 evaluations")],
    k: Annotated[int, typer.Option(help="Argus-Lite subset size")] = 30,
    save: Annotated[
        Path | None, typer.Option(help="Write the subset (task_ids) here, e.g. data/argus_lite.json")
    ] = None,
) -> None:
    """Fit 2PL IRT over agents x tasks, select the Argus-Lite subset, validate rank preservation on held-out agents."""
    from argus.core.store import RunStore, passed_of
    from argus.envs.tasks import load_tasks
    from argus.evaluators.programmatic.outcome import OUTCOME_ID
    from argus.stats.irt import fit_2pl, held_out_validation, matrix, select_subset

    results: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for d in run_dirs:
        st = RunStore(d.parent, d.name)
        ev = st.read_evals(OUTCOME_ID)
        for t in st.iter_trajectories():
            r = ev.get(t.trajectory_id or "")
            if r is not None:
                key = f"{t.agent.architecture}@{t.agent.backbone_provider}/{t.agent.backbone_model}"
                results[key][t.task_id].append(1.0 if passed_of(r) else 0.0)
    if len(results) < 2:
        typer.echo("need outcome@2 evaluations for at least 2 agents", err=True)
        raise typer.Exit(1)
    env = {t.task_id: t.env for t in load_tasks()}
    agents, tasks, y, mask = matrix(results)
    fit = fit_2pl(y, mask, agents=agents, tasks=tasks)
    subset = select_subset(fit, min(k, len(tasks)), task_env=env)
    val = held_out_validation(results, min(k, len(tasks)), task_env=env)
    out = {
        "agents": agents,
        "n_tasks": len(tasks),
        "k": len(subset),
        "subset": subset,
        "ability": {a: round(float(t), 4) for a, t in zip(agents, fit.theta, strict=True)},
        "held_out_validation": val,
        "items": fit.item_params(),
        "caveat": "few agents: item parameters and the rank check are weak; refit as more agents are evaluated",
    }
    if save is not None:
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_text(
            json.dumps(
                {
                    "task_ids": subset,
                    "k": len(subset),
                    "fit_from": [str(d) for d in run_dirs],
                    "held_out_kendall_tau": val.get("kendall_tau"),
                },
                indent=2,
            )
        )
    typer.echo(json.dumps({k_: v for k_, v in out.items() if k_ != "items"}, indent=2))


def canary_cmd(
    provider: str,
    model: str,
    state_dir: Annotated[Path, typer.Option()] = Path(".argus_cache"),
    providers: Annotated[Path, typer.Option()] = Path("configs/providers.yaml"),
) -> None:
    """Contamination check: ask PROVIDER/MODEL to complete the Argus canary prefix (one utility call)."""
    import asyncio

    from argus.gateway.factory import build_gateway, load_dotenv
    from argus.robustness.canary_check import canary_check

    load_dotenv()
    gw = build_gateway(providers_path=providers, state_dir=state_dir)
    typer.echo(json.dumps(asyncio.run(canary_check(gw, provider, model)), indent=2))
