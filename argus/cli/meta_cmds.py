"""CLI for Phase 5: ``argus label plan|synth|serve`` and ``argus meta`` (judge reliability + bias probes).

Why this module exists: thin wrappers over ``argus.meta`` and ``argus.server.labeling``. Synthetic placeholder
labels go to a *separate* file (``data/labels/synthetic_labels.jsonl``), so they can never mix with real labels.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer

from argus.meta.labels import LABELS_DIR

label_app = typer.Typer(help="Human labelling: plan, synthetic placeholder, UI.", no_args_is_help=True)


@label_app.command("plan")
def label_plan(
    run_dir: Annotated[list[Path], typer.Argument(help="One or more runs/<run_id> to sample from")],
    n: int = 150,
    n_rubric: int = 60,
    n_relabel: int = 30,
    seed: int = 0,
    out: Annotated[Path, typer.Option()] = LABELS_DIR / "plan.json",
) -> None:
    """Fix the stratified labelling sample (before any judge tuning): 150 items, 60 rubric, 30 re-label."""
    from argus.core.store import RunStore
    from argus.meta.labels import sampling_plan

    trajs = [t for d in run_dir for t in RunStore(d.parent, d.name).iter_trajectories()]
    plan = sampling_plan(trajs, n=n, n_rubric=n_rubric, n_relabel=n_relabel, seed=seed)
    plan.save(out)
    strata: dict[str, int] = {}
    for i in plan.items:
        strata[i.stratum] = strata.get(i.stratum, 0) + 1
    typer.echo(json.dumps({"plan": str(out), "items": len(plan.items), "strata": strata}, indent=2))


@label_app.command("synth")
def label_synth(
    run_dir: Annotated[Path, typer.Argument()],
    noise: float = 0.1,
    seed: int = 0,
    out: Annotated[Path, typer.Option()] = LABELS_DIR / "synthetic_labels.jsonl",
) -> None:
    """Write PLACEHOLDER labels (programmatic outcome + noise), clearly marked synthetic, to a separate file."""
    from argus.core.store import RunStore, passed_of
    from argus.evaluators.programmatic.outcome import OUTCOME_ID
    from argus.meta.labels import LabelStore, synthetic_labels

    store = RunStore(run_dir.parent, run_dir.name)
    outcome = {tid: passed_of(r) for tid, r in store.read_evals(OUTCOME_ID).items()}
    if not outcome:
        typer.echo("run `argus eval RUN_DIR` first (needs outcome@2)", err=True)
        raise typer.Exit(1)
    labels = synthetic_labels(list(store.iter_trajectories()), outcome, noise=noise, seed=seed)
    out.unlink(missing_ok=True)
    ls = LabelStore(out)
    for lab in labels:
        ls.append(lab)
    typer.echo(json.dumps({"written": len(labels), "file": str(out), "synthetic": True}))


@label_app.command("serve")
def label_serve(
    runs_dir: Annotated[Path, typer.Option()] = Path("runs"),
    plan: Annotated[Path, typer.Option()] = LABELS_DIR / "plan.json",
    labels: Annotated[Path, typer.Option()] = LABELS_DIR / "labels.jsonl",
    labeller: Annotated[str, typer.Option()] = "labeller-1",
    port: int = 8765,
) -> None:
    """Start the labelling UI on http://127.0.0.1:PORT (localhost only)."""
    import uvicorn

    from argus.server.labeling import create_app

    uvicorn.run(create_app(runs_dir, plan, labels, labeller), host="127.0.0.1", port=port)


def meta_cmd(
    run_dir: Annotated[Path, typer.Argument(help="runs/<run_id> (after `argus judge`)")],
    judges: Annotated[Path, typer.Option(help="Judge config used for `argus judge`")] = Path(
        "configs/judges.yaml"
    ),
    labels: Annotated[Path, typer.Option(help="Labels JSONL")] = LABELS_DIR / "labels.jsonl",
    probes: Annotated[
        str, typer.Option(help="Comma-separated perturbation probes")
    ] = "verbosity,style_markdown,tone_confident,authority",
    probe_n: Annotated[int, typer.Option(help="Base trajectories per probe")] = 10,
    state_dir: Annotated[Path, typer.Option()] = Path(".argus_cache"),
    providers: Annotated[Path, typer.Option()] = Path("configs/providers.yaml"),
) -> None:
    """Judge reliability report: agreement, J, ΔJ, raw vs corrected rates, PPI++, bias probes x mitigations."""
    from argus.core.store import RunStore
    from argus.evaluators.geval.fake_judge import FakeJudge
    from argus.evaluators.geval.judge import GEvalJudge
    from argus.evaluators.judge_config import JudgesFile, build_judges
    from argus.evaluators.replay import replay_gateway
    from argus.gateway.backends import FakeBackend
    from argus.gateway.capabilities import ModelCapabilities
    from argus.gateway.factory import build_gateway, load_dotenv
    from argus.meta.bias_probes import compare_mitigations
    from argus.meta.labels import LabelStore
    from argus.meta.report import build_reliability_report, write_report

    load_dotenv()
    cfg = JudgesFile.load(judges)
    evs = build_judges(cfg)
    gw = build_gateway(
        providers_path=providers, state_dir=state_dir, backends={"fake": FakeBackend(FakeJudge())}
    )
    for m in cfg.models:
        if m.provider == "fake" and m.method == "logprob":
            gw.capabilities.set(
                "fake",
                m.model,
                ModelCapabilities(supports_logprobs=True, max_top_logprobs=20, source="config"),
            )
    store = RunStore(run_dir.parent, run_dir.name)
    base = [t for t in store.iter_trajectories() if t.status == "completed"][:probe_n]
    probe_rows = []
    first = next(
        (e for e in evs if isinstance(e, GEvalJudge) and e.criterion.criterion_id == "task_success"), None
    )
    if first is not None and probes:
        variants = {
            "default": first,
            "normalized": GEvalJudge(first.criterion, first.judge, normalize=True),
            "trace_only": GEvalJudge(first.criterion, first.judge, evidence=False),
        }
        probe_rows = asyncio.run(
            compare_mitigations(
                variants,
                base,
                [p.strip() for p in probes.split(",") if p.strip()],
                gateway=replay_gateway(gw),
            )
        )
    rep = build_reliability_report(
        run_dir, [e.evaluator_id for e in evs], LabelStore(labels), probes=probe_rows
    )
    path = write_report(run_dir, rep)
    typer.echo(path.read_text())
