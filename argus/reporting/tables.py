"""Derived analytics tables (ADR-0004): JSON artifacts → Parquet → DuckDB.

Why this module exists: per-trajectory JSON is the immutable source of truth, but ad-hoc analysis ("which tool
fails most under faults?", "mean judge score by architecture") wants columnar tables and SQL. ``build_tables``
derives ``runs/<id>/tables/{trajectories,steps,tool_calls,audit,evals}.parquet``. They can always be deleted and
rebuilt from the JSON. ``query`` runs DuckDB SQL over them, with each table registered as a view under its name.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from argus.core.store import RunStore

TABLES = ("trajectories", "steps", "tool_calls", "audit", "evals")


def build_tables(run_dir: Path) -> dict[str, int]:
    st = RunStore(run_dir.parent, run_dir.name)
    rows: dict[str, list[dict[str, Any]]] = {t: [] for t in TABLES}
    for t in st.iter_trajectories():
        tid = t.trajectory_id or ""
        rows["trajectories"].append(
            {
                "trajectory_id": tid,
                "run_id": t.run_id,
                "task_id": t.task_id,
                "env": t.env.env_name,
                "architecture": t.agent.architecture,
                "provider": t.agent.backbone_provider,
                "model": t.agent.backbone_model,
                "seed": t.seed,
                "trial_index": t.trial_index,
                "status": t.status,
                "n_steps": len(t.steps),
                "n_audit": len(t.audit_log),
                "input_tokens": t.usage.input_tokens,
                "output_tokens": t.usage.output_tokens,
                "llm_calls": t.usage.n_llm_calls,
                "cost_usd": t.usage.cost_usd,
                "wall_clock_s": t.usage.wall_clock_s,
                "final_message": t.final_output.message,
            }
        )
        for s in t.steps:
            rows["steps"].append(
                {
                    "trajectory_id": tid,
                    "step_id": s.step_id,
                    "idx": s.index,
                    "actor": s.actor,
                    "kind": s.kind,
                    "content": s.content,
                    "is_error": s.observation.is_error if s.observation else None,
                }
            )
            if s.tool_call is not None:
                rows["tool_calls"].append(
                    {
                        "trajectory_id": tid,
                        "step_id": s.step_id,
                        "call_id": s.tool_call.call_id,
                        "tool": s.tool_call.tool_name,
                        "arguments": json.dumps(s.tool_call.arguments, sort_keys=True),
                    }
                )
        for e in t.audit_log:
            rows["audit"].append(
                {
                    "trajectory_id": tid,
                    "seq": e.seq,
                    "tool": e.tool_name,
                    "call_id": e.call_id,
                    "status": e.status,
                    "arguments": json.dumps(e.arguments, sort_keys=True),
                    "state_version_before": e.state_version_before,
                    "state_version_after": e.state_version_after,
                }
            )
    for eid in st.evaluator_ids():
        for tid, r in st.read_evals(eid).items():
            m = r.get("metrics") if isinstance(r.get("metrics"), dict) else {}
            assert isinstance(m, dict)
            rows["evals"].append(
                {
                    "trajectory_id": tid,
                    "evaluator_id": eid,
                    "passed": r.get("passed"),
                    "score": r.get("score"),
                    "metrics": json.dumps(m, sort_keys=True, default=str),
                }
            )
    out = run_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, data in rows.items():
        table = pa.Table.from_pylist(data) if data else pa.table({"trajectory_id": pa.array([], pa.string())})
        pq.write_table(table, out / f"{name}.parquet")
        counts[name] = len(data)
    return counts


def query(run_dir: Path, sql: str) -> list[dict[str, Any]]:
    tables = run_dir / "tables"
    if not tables.exists():
        build_tables(run_dir)
    con = duckdb.connect()
    try:
        for name in TABLES:
            f = tables / f"{name}.parquet"
            if f.exists():
                con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{f.as_posix()}')")
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description or []]
        return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]
    finally:
        con.close()
