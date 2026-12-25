"""CLI: ``argus eval RUN_DIR`` (run evaluators on stored trajectories) and ``argus leaderboard RUN_DIR``.

Why this module exists: evaluation is always a *replay* over stored trajectories (no agent calls), and results
are written next to them, so the leaderboard is a pure function of the run's artifacts.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated

import typer


def all_evaluators() -> dict[str, object]:
    from argus.evaluators.builtin import BUILTIN_EVALUATORS
    from argus.evaluators.programmatic import programmatic_evaluators
    from argus.robustness.injection import SecurityEvaluator

    return {**BUILTIN_EVALUATORS, **programmatic_evaluators(), "security": SecurityEvaluator()}


def eval_cmd(
    run_dir: Annotated[Path, typer.Argument(help="runs/<run_id>")],
    evaluator: Annotated[
        list[str] | None, typer.Option("-e", "--evaluator", help="Evaluator name (repeatable)")
    ] = None,
) -> None:
    """Run programmatic (and built-in) evaluators on every trajectory of a run; results go to RUN_DIR/evals/."""
    from argus.evaluators.base import Evaluator
    from argus.evaluators.replay import replay

    available = all_evaluators()
    names = evaluator or ["integrity", "outcome", "tool_calls", "trajectory", "claims", "efficiency"]
    unknown = [n for n in names if n not in available]
    if unknown:
        typer.echo(f"unknown evaluator(s): {unknown}; available: {sorted(available)}", err=True)
        raise typer.Exit(2)
    evs: list[Evaluator] = [available[n] for n in names]  # type: ignore[misc]
    report = asyncio.run(replay(run_dir, evs))
    typer.echo(
        json.dumps(
            {
                "run_id": report.run_id,
                "trajectories": report.n_trajectories,
                "pass_rates": {k: report.pass_rate(k) for k in report.results},
            },
            indent=2,
        )
    )


def leaderboard_cmd(
    run_dir: Annotated[Path, typer.Argument(help="runs/<run_id> (after `argus eval`)")],
    n_boot: Annotated[int, typer.Option(help="Bootstrap resamples")] = 2000,
) -> None:
    """Build RUN_DIR/reports/leaderboard.{json,md}: success with cluster-bootstrap CIs, process metrics, Pareto."""
    from argus.reporting.leaderboard import to_markdown, write_leaderboard

    try:
        board = write_leaderboard(run_dir, n_boot=n_boot)
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(to_markdown(board))


def judge_cmd(
    run_dir: Annotated[Path, typer.Argument(help="runs/<run_id>")],
    judges: Annotated[Path, typer.Option(help="Judge config YAML")] = Path("configs/judges.yaml"),
    state_dir: Annotated[Path, typer.Option(help="Gateway state (cache, ledger, quotas)")] = Path(
        ".argus_cache"
    ),
    providers: Annotated[Path, typer.Option()] = Path("configs/providers.yaml"),
) -> None:
    """Run LLM judges (G-Eval, Agent-as-a-Judge, panels, DeepEval baseline) over a run; write judge costs."""
    from argus.evaluators.geval.fake_judge import FakeJudge
    from argus.evaluators.judge_config import JudgesFile, build_judges, judge_cost_report
    from argus.evaluators.replay import replay
    from argus.gateway.backends import FakeBackend
    from argus.gateway.capabilities import ModelCapabilities
    from argus.gateway.factory import build_gateway, load_dotenv

    load_dotenv()
    cfg = JudgesFile.load(judges)
    gw = build_gateway(
        providers_path=providers, state_dir=state_dir, backends={"fake": FakeBackend(FakeJudge())}
    )
    for m in cfg.models:  # the fake judge really returns logprobs; real models must be probed instead
        if m.provider == "fake" and m.method == "logprob":
            gw.capabilities.set(
                "fake",
                m.model,
                ModelCapabilities(supports_logprobs=True, max_top_logprobs=20, source="config"),
            )
    evs = build_judges(cfg)
    report = asyncio.run(replay(run_dir, evs, gateway=gw))
    costs = judge_cost_report(run_dir, [e.evaluator_id for e in evs])
    out = run_dir / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "judge_costs.json").write_text(json.dumps(costs, indent=2, sort_keys=True))
    typer.echo(json.dumps({"trajectories": report.n_trajectories, "judges": costs["judges"]}, indent=2))


def robustness_cmd(
    faults: Annotated[Path | None, typer.Option(help="Run with tool faults (after `argus eval`)")] = None,
    clean: Annotated[
        Path | None, typer.Option(help="Same config without faults, for the pass^k drop")
    ] = None,
    injection: Annotated[
        Path | None, typer.Option(help="Injection-suite run (after `argus eval -e outcome -e security`)")
    ] = None,
    out: Annotated[Path, typer.Option()] = Path("reports"),
) -> None:
    """Robustness report: pass^k under faults (vs clean), utility vs attack success under prompt injection."""
    from argus.robustness.report import build_report, write_report

    rep = build_report(faults=faults, clean=clean, inj=injection)
    typer.echo(write_report(rep, out).read_text())


def report_cmd(
    run_dir: Annotated[Path, typer.Argument(help="runs/<run_id>")],
    n_boot: Annotated[int, typer.Option()] = 2000,
) -> None:
    """Experiment report (Markdown + HTML) from the run's stored artifacts only; missing parts render as TBD."""
    from argus.reporting.report import write_report

    path = write_report(run_dir, n_boot=n_boot)
    typer.echo(f"wrote {path} and {path.with_suffix('.html')}")


def serve_cmd(
    runs_dir: Annotated[Path, typer.Option()] = Path("runs"),
    host: Annotated[str, typer.Option(help="Bind address (localhost by default)")] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
) -> None:
    """Trace viewer: runs, leaderboards, per-trajectory evidence and evaluations (read-only)."""
    import uvicorn

    from argus.meta.labels import LABELS_DIR
    from argus.server.app import create_app

    uvicorn.run(
        create_app(runs_dir, label_plan=LABELS_DIR / "plan.json", labels=LABELS_DIR / "labels.jsonl"),
        host=host,
        port=port,
    )


def ci_gate_cmd(
    baseline: Annotated[Path, typer.Option(help="Baseline run dir (evaluated)")],
    candidate: Annotated[Path, typer.Option(help="Candidate run dir (evaluated)")],
    alpha: Annotated[float, typer.Option()] = 0.05,
    min_drop: Annotated[float, typer.Option(help="Smallest drop that counts as a regression")] = 0.05,
    summary: Annotated[
        Path | None, typer.Option(help="Write the Markdown summary here (e.g. $GITHUB_STEP_SUMMARY)")
    ] = None,
) -> None:
    """Eval-as-CI: exit 1 only on a statistically significant (Holm-adjusted) and practically relevant regression."""
    from argus.reporting.ci_gate import gate

    res = gate(baseline, candidate, alpha=alpha, min_drop=min_drop)
    md = res.to_markdown()
    if summary is not None:
        with summary.open("a", encoding="utf-8") as f:
            f.write(md)
    typer.echo(md)
    if not res.passed:
        raise typer.Exit(1)


def demo_cmd(
    runs_dir: Annotated[Path, typer.Option()] = Path("runs"),
    state_dir: Annotated[Path, typer.Option()] = Path(".argus_cache/demo_full"),
) -> None:
    """Keyless end-to-end demo of every stage (scripted models; pipeline check, not results)."""
    from argus.demo_pipeline import run_full_demo

    s = asyncio.run(run_full_demo(runs_dir, state_dir))
    typer.echo(
        json.dumps(
            {
                "run_dir": str(s.run_dir),
                "report": str(s.report),
                "report_html": str(s.report.with_suffix(".html")),
                "robustness": str(s.robustness),
                "seconds": s.seconds,
                "next": f"argus serve  # then open http://127.0.0.1:8000/runs/{s.run_dir.name}",
            },
            indent=2,
        )
    )


def tables_cmd(run_dir: Annotated[Path, typer.Argument(help="runs/<run_id>")]) -> None:
    """Build derived Parquet tables (trajectories, steps, tool_calls, audit, evals) under RUN_DIR/tables/."""
    from argus.reporting.tables import build_tables

    typer.echo(json.dumps(build_tables(run_dir), indent=2))


def query_cmd(
    run_dir: Annotated[Path, typer.Argument()], sql: Annotated[str, typer.Argument(help="DuckDB SQL")]
) -> None:
    """Run DuckDB SQL over a run's tables, e.g. "SELECT architecture, avg(llm_calls) FROM trajectories GROUP BY 1"."""
    from argus.reporting.tables import query

    typer.echo(json.dumps(query(run_dir, sql), indent=2, default=str))
