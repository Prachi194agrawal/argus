"""``argus`` CLI entry point (Typer).

Why this module exists: thin command wrappers around library functions, so everything the CLI does
is also testable as plain Python. Results go to stdout, diagnostics to stderr.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Annotated

import typer

from argus.core.store import RunStore
from argus.core.trajectory import trajectory_json_schema

app = typer.Typer(help="Argus: evaluation framework for agentic LLM pipelines.", no_args_is_help=True)
gateway_app = typer.Typer(
    help="Gateway tools: ledger, capability probes, provider discovery.", no_args_is_help=True
)
app.add_typer(gateway_app, name="gateway")

from argus.cli.run_cmds import reference_app, run_cmd, tasks_app  # noqa: E402

app.add_typer(tasks_app, name="tasks")
app.add_typer(reference_app, name="reference")
app.command("run")(run_cmd)

from argus.cli.eval_cmds import (  # noqa: E402
    ci_gate_cmd,
    demo_cmd,
    eval_cmd,
    judge_cmd,
    leaderboard_cmd,
    query_cmd,
    report_cmd,
    robustness_cmd,
    serve_cmd,
    tables_cmd,
)

app.command("eval")(eval_cmd)
app.command("leaderboard")(leaderboard_cmd)
app.command("judge")(judge_cmd)
app.command("robustness")(robustness_cmd)
app.command("report")(report_cmd)
app.command("serve")(serve_cmd)
app.command("ci-gate")(ci_gate_cmd)
app.command("demo")(demo_cmd)
app.command("tables")(tables_cmd)
app.command("query")(query_cmd)

from argus.cli.meta_cmds import label_app, meta_cmd  # noqa: E402

app.add_typer(label_app, name="label")
app.command("meta")(meta_cmd)

from argus.cli.stats_cmds import canary_cmd, irt_cmd, power_cmd  # noqa: E402

app.command("power")(power_cmd)
app.command("irt")(irt_cmd)
app.command("canary")(canary_cmd)


@app.command("demo-trace")
def demo_trace(
    runs_dir: Annotated[Path, typer.Option(help="Where run directories are written.")] = Path("runs"),
    state_dir: Annotated[Path, typer.Option(help="Gateway state (cache, ledger).")] = Path(
        ".argus_cache/demo"
    ),
    otlp_endpoint: Annotated[
        str | None,
        typer.Option(
            help="OTLP/HTTP traces URL, e.g. http://localhost:4318/v1/traces (Jaeger). "
            "Defaults to $OTEL_EXPORTER_OTLP_TRACES_ENDPOINT if set."
        ),
    ] = None,
) -> None:
    """Run the offline scripted demo episode and write spans, trajectory and replay results."""
    from argus.demo import run_demo

    endpoint = otlp_endpoint or os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    res = asyncio.run(run_demo(runs_dir, state_dir=state_dir, otlp_endpoint=endpoint))
    typer.echo(
        json.dumps(
            {
                "run_dir": str(res.run_dir),
                "trajectory_id": res.trajectory_id,
                "trace_id": res.trace_id,
                "traces_jsonl": str(res.traces_jsonl),
                "integrity_pass_rate": res.replay.pass_rate("integrity@1"),
                "jaeger_url": f"http://localhost:16686/trace/{res.trace_id}" if endpoint else None,
            },
            indent=2,
        )
    )


@app.command()
def replay(
    run_dir: Annotated[Path, typer.Argument(help="runs/<run_id> directory")],
    evaluator: Annotated[
        list[str] | None, typer.Option("--evaluator", "-e", help="Built-in evaluator name (repeatable).")
    ] = None,
) -> None:
    """Re-run evaluators on stored trajectories (no agent calls)."""
    from argus.evaluators.builtin import BUILTIN_EVALUATORS
    from argus.evaluators.replay import replay as do_replay

    names = evaluator or list(BUILTIN_EVALUATORS)
    unknown = [n for n in names if n not in BUILTIN_EVALUATORS]
    if unknown:
        typer.echo(f"unknown evaluator(s): {unknown}; available: {sorted(BUILTIN_EVALUATORS)}", err=True)
        raise typer.Exit(2)
    report = asyncio.run(do_replay(run_dir, [BUILTIN_EVALUATORS[n] for n in names]))
    typer.echo(
        json.dumps(
            {
                "run_id": report.run_id,
                "n_trajectories": report.n_trajectories,
                "pass_rates": {k: report.pass_rate(k) for k in report.results},
            },
            indent=2,
        )
    )


@app.command()
def verify(run_dir: Annotated[Path, typer.Argument(help="runs/<run_id> directory")]) -> None:
    """Check run artifacts against MANIFEST.json and re-validate every trajectory hash."""
    store = RunStore(run_dir.parent, run_dir.name)
    problems = store.verify()
    try:
        n = sum(1 for _ in store.iter_trajectories())
    except ValueError as e:
        problems.append(f"trajectory validation failed: {e}")
        n = -1
    typer.echo(json.dumps({"run_dir": str(run_dir), "trajectories": n, "problems": problems}, indent=2))
    if problems:
        raise typer.Exit(1)


@app.command()
def schema(out: Annotated[Path, typer.Argument(help="Output path for the Trajectory JSON Schema")]) -> None:
    """Export the Trajectory JSON Schema."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(trajectory_json_schema(), indent=2) + "\n", encoding="utf-8")
    typer.echo(str(out))


@gateway_app.command("ledger")
def ledger(state_dir: Annotated[Path, typer.Option()] = Path(".argus_cache")) -> None:
    """Summarise the cost ledger (calls, tokens, actual and hypothetical cost)."""
    from argus.gateway.ledger import Ledger

    led = Ledger(state_dir / "ledger.sqlite")
    typer.echo(json.dumps({"total_cost_usd": led.total_cost(), "by_model": led.summary()}, indent=2))


@gateway_app.command("probe")
def probe(
    provider: str,
    model: str,
    providers_path: Annotated[Path, typer.Option("--providers")] = Path("configs/providers.yaml"),
    state_dir: Annotated[Path, typer.Option()] = Path(".argus_cache"),
    top_logprobs: int = 5,
) -> None:
    """Probe whether a model really returns logprobs (uses one request of quota)."""
    from argus.gateway.factory import build_gateway, load_dotenv

    load_dotenv()
    gw = build_gateway(providers_path=providers_path, state_dir=state_dir)
    caps = asyncio.run(gw.probe_capabilities(provider, model, top_logprobs))
    typer.echo(caps.model_dump_json(indent=2))


@gateway_app.command("discover")
def discover_cmd(
    provider: str,
    probe: Annotated[
        list[str] | None,
        typer.Option(
            "--probe",
            help="Model to send one live request to, to read its limits (1 request each).",
        ),
    ] = None,
    providers_path: Annotated[Path, typer.Option("--providers")] = Path("configs/providers.yaml"),
    state_dir: Annotated[Path, typer.Option()] = Path(".argus_cache"),
) -> None:
    """List a provider's real model IDs and read its limits.

    Writes a dated JSON report under STATE_DIR/discovery/. Never edits configs/providers.yaml.
    """
    import httpx

    from argus.gateway.discovery import DiscoveryError, discover
    from argus.gateway.factory import build_gateway, load_dotenv

    load_dotenv()
    gw = build_gateway(providers_path=providers_path, state_dir=state_dir)
    key_env = gw.providers.provider(provider).api_key_env

    async def _run() -> str:
        async with httpx.AsyncClient(timeout=30) as client:
            report = await discover(
                provider,
                api_key=os.environ.get(key_env) if key_env else None,
                client=client,
                gateway=gw,
                probe_models=list(probe or []),
            )
        return report.model_dump_json(indent=2)

    try:
        text = asyncio.run(_run())
    except DiscoveryError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from e
    out_dir = state_dir / "discovery"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{provider}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(text)
    typer.echo(text)
    typer.echo(f"report written to {out}", err=True)


if __name__ == "__main__":  # pragma: no cover
    app()
