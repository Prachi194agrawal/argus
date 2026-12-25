"""End-to-end: offline demo is reproducible, and the CLI commands work."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from argus.cli.main import app
from argus.demo import run_demo

runner = CliRunner()


async def test_demo_is_reproducible(tmp_path: Path) -> None:
    first = await run_demo(tmp_path / "runs", state_dir=tmp_path / "state")
    second = await run_demo(tmp_path / "runs", state_dir=tmp_path / "state")  # served from cache
    assert first.trajectory_id == second.trajectory_id
    assert first.replay.pass_rate("integrity@1") == 1.0
    assert first.traces_jsonl.exists() and first.ledger_rows == 3 and second.ledger_rows == 6
    assert len(list((first.run_dir / "trajectories").glob("*.json"))) == 1


def test_cli_end_to_end(tmp_path: Path) -> None:
    runs, state = tmp_path / "runs", tmp_path / "state"
    r = runner.invoke(app, ["demo-trace", "--runs-dir", str(runs), "--state-dir", str(state)])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    run_dir = Path(out["run_dir"])
    assert out["integrity_pass_rate"] == 1.0 and out["jaeger_url"] is None

    r = runner.invoke(app, ["replay", str(run_dir), "-e", "integrity"])
    assert r.exit_code == 0 and json.loads(r.output)["pass_rates"] == {"integrity@1": 1.0}
    assert runner.invoke(app, ["replay", str(run_dir), "-e", "nope"]).exit_code == 2

    r = runner.invoke(app, ["verify", str(run_dir)])
    assert r.exit_code == 0 and json.loads(r.output)["problems"] == []
    traj = next((run_dir / "trajectories").glob("*.json"))
    traj.write_text(traj.read_text().replace("Refund of $42.00", "Refund of $4200"))
    r = runner.invoke(app, ["verify", str(run_dir)])
    assert r.exit_code == 1 and "modified" in r.output and "validation failed" in r.output

    schema_path = tmp_path / "schema.json"
    assert runner.invoke(app, ["schema", str(schema_path)]).exit_code == 0
    assert json.loads(schema_path.read_text())["title"] == "Trajectory"

    r = runner.invoke(app, ["gateway", "ledger", "--state-dir", str(state)])
    assert r.exit_code == 0 and json.loads(r.output)["total_cost_usd"] == 0.0
