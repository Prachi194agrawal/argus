"""Phase 8: experiment report, trace viewer, CI gate, Parquet/DuckDB tables, keyless end-to-end demo."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from argus.cli.main import app
from argus.core.config import RunConfig
from argus.core.store import RunStore
from argus.evaluators.base import EvalResult
from argus.evaluators.programmatic import programmatic_evaluators
from argus.evaluators.programmatic.outcome import OUTCOME_ID
from argus.evaluators.replay import replay
from argus.reporting.ci_gate import gate
from argus.reporting.report import build_report, to_html, write_report
from argus.reporting.tables import build_tables, query
from argus.runner.run import run_config
from argus.server.app import channel_crosscheck, create_app, link_citations

runner = CliRunner()
CFG = {
    "name": "p8",
    "seeds": [0],
    "preregistration": {
        "primary_metric": "success",
        "comparison": "c",
        "test": "paired_cluster_bootstrap",
        "alpha": 0.05,
    },
    "agents": [
        {"architecture": a, "backbone": {"provider": "fake", "model": "scripted", "role": "agent_backbone"}}
        for a in ("react", "supervisor")
    ],
    "user_sim": {"provider": "fake", "model": "scripted", "role": "user_sim"},
    "task_ids": [
        "retail-order_status-001",
        "retail-cancel-001",
        "retail-refund_single-001",
        "workspace-fact_lookup-001",
        "workspace-file_ops-001",
        "retail-refund_late-001",
    ],
}


@pytest.fixture(scope="module")
def evaluated_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import asyncio

    root = tmp_path_factory.mktemp("p8")

    async def go() -> Path:
        rep = await run_config(
            RunConfig.model_validate(CFG), runs_dir=root / "runs", state_dir=root / "state"
        )
        await replay(rep.run_dir, list(programmatic_evaluators().values()))
        return rep.run_dir

    return asyncio.run(go())


def test_report_markdown_and_html(evaluated_run: Path) -> None:
    md = build_report(evaluated_run, n_boot=200)
    assert "Scripted test models only" in md and "Pre-registration" in md and "Leaderboard" in md
    assert "TBD (run `argus judge`)" in md and "TBD (run `argus meta`)" in md
    path = write_report(evaluated_run, n_boot=200)
    html = path.with_suffix(".html").read_text()
    assert "<table>" in html and "<h1>" in html and "<code>" in html
    assert "<b>x</b>" in to_html("**x**\n- item\n> quote\n| a | b |\n|---|---|\n| 1 | 2 |", "t")


def test_trace_viewer(evaluated_run: Path) -> None:
    c = TestClient(create_app(evaluated_run.parent))
    assert evaluated_run.name in c.get("/").text
    run_page = c.get(f"/runs/{evaluated_run.name}")
    assert run_page.status_code == 200 and "outcome@2" in run_page.text
    t = next(RunStore(evaluated_run.parent, evaluated_run.name).iter_trajectories())
    page = c.get(f"/runs/{evaluated_run.name}/t/{t.trajectory_id}")
    assert (
        page.status_code == 200
        and "Audit log (environment)" in page.text
        and "channels consistent" in page.text
    )
    assert "id='s0'" in page.text and "outcome@2" in page.text
    api = c.get(f"/api/runs/{evaluated_run.name}/t/{t.trajectory_id}").json()
    assert api["crosscheck"] == {"calls_without_audit": [], "audit_without_call": []} and api["evaluations"]
    assert (
        c.get("/runs/../etc").status_code == 404
        and c.get(f"/runs/{evaluated_run.name}/t/sha256:" + "0" * 64).status_code == 404
    )
    assert c.get(f"/runs/{evaluated_run.name}/report").status_code in (200, 404)
    assert (
        link_citations("bad [s3] and [a1] <x>")
        == 'bad <a href="#s3">[s3]</a> and <a href="#a1">[a1]</a> &lt;x&gt;'
    )
    forged = t.model_copy(update={"audit_log": t.audit_log[1:]}) if t.audit_log else t
    if t.audit_log:
        assert channel_crosscheck(forged)["calls_without_audit"]


def test_ci_gate_passes_unchanged_and_fails_on_regression(evaluated_run: Path, tmp_path: Path) -> None:
    same = gate(evaluated_run, evaluated_run, n_boot=500)
    assert same.passed and len(same.rows) == 2 and "PASS" in same.to_markdown()
    cand_root = tmp_path / "cand"
    shutil.copytree(evaluated_run, cand_root / evaluated_run.name, ignore=shutil.ignore_patterns("evals"))
    st = RunStore(cand_root, evaluated_run.name)
    for t in st.iter_trajectories():
        st.put_eval(
            OUTCOME_ID,
            t.trajectory_id or "",
            EvalResult(evaluator_id=OUTCOME_ID, trajectory_id=t.trajectory_id or "", passed=False),
        )
    worse = gate(evaluated_run, st.path, n_boot=500, min_drop=0.05)
    assert not worse.passed and all(r["regression"] for r in worse.rows) and "FAIL" in worse.to_markdown()
    r = runner.invoke(
        app,
        [
            "ci-gate",
            "--baseline",
            str(evaluated_run),
            "--candidate",
            str(st.path),
            "--summary",
            str(tmp_path / "summary.md"),
        ],
    )
    assert r.exit_code == 1 and "FAIL" in (tmp_path / "summary.md").read_text()
    with pytest.raises(ValueError, match="argus eval"):
        gate(evaluated_run, tmp_path / "nope" / "x")


def test_tables_and_query(evaluated_run: Path) -> None:
    counts = build_tables(evaluated_run)
    assert counts["trajectories"] == 12 and counts["audit"] == counts["tool_calls"] > 0
    rows = query(evaluated_run, "SELECT architecture, count(*) AS n FROM trajectories GROUP BY 1 ORDER BY 1")
    assert rows == [{"architecture": "react", "n": 6}, {"architecture": "supervisor", "n": 6}]
    joined = query(evaluated_run, f"SELECT count(*) AS n FROM evals WHERE evaluator_id = '{OUTCOME_ID}'")
    assert joined[0]["n"] == 12


async def test_full_demo(tmp_path: Path) -> None:
    from argus.demo_pipeline import run_full_demo

    s = await run_full_demo(tmp_path / "runs", tmp_path / "state", probe_n=2)
    assert s.report.exists() and s.report.with_suffix(".html").exists() and s.robustness.exists()
    reports = s.run_dir / "reports"
    for name in ("leaderboard.md", "judge_costs.json", "judge_reliability.md", "robustness.md"):
        assert (reports / name).exists(), name
    assert "SYNTHETIC PLACEHOLDER LABELS" in (reports / "judge_reliability.md").read_text()
    assert s.seconds < 600
