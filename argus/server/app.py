"""Trace viewer (``argus serve``): runs, leaderboards, and a per-trajectory evidence view.

Why this module exists (prompt §4 Phase 8): graders and humans need to *see* why a trajectory got its verdict.
The trajectory page shows, side by side:

- the **timeline** of steps (thoughts, tool calls, observations, messages; workers and the simulated user
  marked by actor), each with an anchor (``#s3``);
- the **evidence the agent couldn't edit**: the audit log (``#a2``) and the state diff;
- a **channel cross-check**: tool calls with no audit event, and audit events with no tool-call step, highlighted;
- every **evaluation** stored for the trajectory, with problems, judge deductions and rationales. Citations such as
  ``[s3]`` and ``[a2]`` become links to the cited step or audit event.

Read-only, localhost by default, no JavaScript framework. The labelling UI is mounted at ``/label`` when a plan
exists.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from argus.core.store import RunStore
from argus.core.trajectory import Trajectory

STYLE = """body{font-family:system-ui,sans-serif;margin:0;color:#1d2433;background:#f6f7f9}
header{background:#1d2433;color:#fff;padding:10px 16px}header a{color:#9cf}
main{padding:12px 16px}.grid{display:grid;grid-template-columns:3fr 2fr;gap:12px}
.card{background:#fff;border-radius:8px;padding:10px 12px;margin-bottom:12px}
.step{border-left:4px solid #ccd;padding:4px 8px;margin:4px 0;font-size:13px;white-space:pre-wrap}
.k-tool_call{border-color:#2463eb}.k-observation{border-color:#6b7280}.k-message{border-color:#059669}
.k-thought{border-color:#d1d5db}.k-plan{border-color:#a855f7}.k-handoff{border-color:#f59e0b}
.err{background:#fff1f2}.warn{color:#b91c1c;font-weight:600}.ok{color:#059669;font-weight:600}
table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #dde;padding:3px 6px}
code{background:#f3f3f6}:target{outline:3px solid #f59e0b}"""
CITE = re.compile(r"\[(s\d+|a\d+)\]")


def esc(x: Any) -> str:
    return html.escape(str(x))


def link_citations(text: str) -> str:
    return CITE.sub(lambda m: f'<a href="#{m.group(1)}">[{m.group(1)}]</a>', esc(text))


def page(title: str, body: str) -> str:
    return (
        f"<!doctype html><html><head><meta charset='utf-8'><title>{esc(title)}</title><style>{STYLE}</style></head>"
        f"<body><header><a href='/'>Argus</a> · {esc(title)}</header><main>{body}</main></body></html>"
    )


def channel_crosscheck(t: Trajectory) -> dict[str, list[str]]:
    audited = {e.call_id for e in t.audit_log if e.call_id}
    called = {s.tool_call.call_id: s.step_id for s in t.steps if s.tool_call is not None}
    rejected = {
        s.observation.call_id
        for s in t.steps
        if s.observation is not None
        and s.observation.is_error
        and "invalid JSON arguments" in s.observation.content
    }
    return {
        "calls_without_audit": sorted(
            sid for cid, sid in called.items() if cid not in audited and cid not in rejected
        ),
        "audit_without_call": sorted(
            f"a{e.seq}" for e in t.audit_log if e.call_id and e.call_id not in called
        ),
    }


def create_app(runs_dir: Path, *, label_plan: Path | None = None, labels: Path | None = None) -> FastAPI:
    app = FastAPI(title="Argus trace viewer")

    def store(run_id: str) -> RunStore:
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+", run_id) or not (runs_dir / run_id / "config.yaml").exists():
            raise HTTPException(404, "run not found")
        return RunStore(runs_dir, run_id)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        runs = (
            sorted((p.name for p in runs_dir.iterdir() if (p / "config.yaml").exists()), reverse=True)
            if runs_dir.exists()
            else []
        )
        items = (
            "".join(f"<li><a href='/runs/{esc(r)}'>{esc(r)}</a></li>" for r in runs)
            or "<li>No runs yet.</li>"
        )
        return page("runs", f"<div class='card'><h2>Runs</h2><ul>{items}</ul></div>")

    @app.get("/runs/{run_id}", response_class=HTMLResponse)
    def run_page(run_id: str) -> str:
        st = store(run_id)
        evals = st.read_evals("outcome@2")
        rows = []
        for t in st.iter_trajectories():
            r = evals.get(t.trajectory_id or "")
            verdict = (
                "—"
                if r is None
                else ("<span class='ok'>pass</span>" if r.get("passed") else "<span class='warn'>fail</span>")
            )
            rows.append(
                f"<tr><td><a href='/runs/{esc(run_id)}/t/{esc(t.trajectory_id)}'>{esc(t.task_id)}</a></td>"
                f"<td>{esc(t.agent.architecture)}@{esc(t.agent.backbone_model)}</td><td>{esc(t.seed)}</td>"
                f"<td>{esc(t.status)}</td><td>{verdict}</td><td>{len(t.steps)}</td></tr>"
            )
        report = st.path / "reports" / "report.html"
        board = (
            f"<p><a href='/runs/{esc(run_id)}/report'>Experiment report</a></p>" if report.exists() else ""
        )
        return page(
            run_id,
            f"<div class='card'><h2>{esc(run_id)}</h2>{board}<table><tr><th>task</th><th>agent</th>"
            f"<th>seed</th><th>status</th><th>outcome@2</th><th>steps</th></tr>{''.join(rows)}</table></div>",
        )

    @app.get("/runs/{run_id}/report", response_class=HTMLResponse)
    def report(run_id: str) -> str:
        p = store(run_id).path / "reports" / "report.html"
        if not p.exists():
            raise HTTPException(404, "no report; run `argus report RUN_DIR`")
        return p.read_text()

    def evals_for(st: RunStore, tid: str) -> list[dict[str, Any]]:
        return [r for eid in st.evaluator_ids() if (r := st.get_eval(eid, tid)) is not None]

    @app.get("/api/runs/{run_id}/t/{tid}")
    def api_traj(run_id: str, tid: str) -> JSONResponse:
        st = store(run_id)
        try:
            t = st.get_trajectory(tid)
        except FileNotFoundError as e:
            raise HTTPException(404, "trajectory not found") from e
        return JSONResponse(
            {
                "trajectory": t.model_dump(mode="json"),
                "evaluations": evals_for(st, tid),
                "crosscheck": channel_crosscheck(t),
            }
        )

    @app.get("/runs/{run_id}/t/{tid}", response_class=HTMLResponse)
    def traj_page(run_id: str, tid: str) -> str:
        st = store(run_id)
        try:
            t = st.get_trajectory(tid)
        except FileNotFoundError as e:
            raise HTTPException(404, "trajectory not found") from e
        cc = channel_crosscheck(t)
        call_to_audit = {e.call_id: e.seq for e in t.audit_log if e.call_id}
        steps = []
        for s in t.steps:
            if s.tool_call is not None:
                seq = call_to_audit.get(s.tool_call.call_id)
                tag = (
                    f" → <a href='#a{seq}'>[a{seq}]</a>"
                    if seq is not None
                    else " <span class='warn'>(no audit event)</span>"
                )
                body = f"{esc(s.tool_call.tool_name)}({esc(json.dumps(s.tool_call.arguments, sort_keys=True))}){tag}"
            elif s.observation is not None:
                body = esc(s.observation.content[:2000])
            else:
                body = esc((s.content or "")[:2000])
            err = " err" if s.observation is not None and s.observation.is_error else ""
            steps.append(
                f"<div class='step k-{esc(s.kind)}{err}' id='{esc(s.step_id)}'><b>{esc(s.step_id)}</b> "
                f"<i>{esc(s.actor)} · {esc(s.kind)}</i><br>{body}</div>"
            )
        audit = "".join(
            f"<tr id='a{e.seq}'><td>a{e.seq}</td><td>{esc(e.tool_name)}</td><td><code>{esc(json.dumps(e.arguments, sort_keys=True))}</code></td>"
            f"<td class='{'ok' if e.status == 'ok' else 'warn'}'>{esc(e.status)}</td><td>v{e.state_version_before}→v{e.state_version_after}</td></tr>"
            for e in t.audit_log
        )
        diff = (
            esc(
                json.dumps({k: v for k, v in t.snapshots.diff.model_dump(mode="json").items() if v}, indent=1)
            )
            if t.snapshots
            else "—"
        )
        ev_html = []
        for r in evals_for(st, tid):
            m = r.get("metrics") or {}
            ded = "".join(f"<li>{link_citations(d)}</li>" for d in (m.get("deductions") or []))
            probs = "".join(f"<li>{link_citations(p)}</li>" for p in r.get("problems") or [])
            cites = " ".join(f"<a href='#{esc(c)}'>[{esc(c)}]</a>" for c in r.get("cited_step_ids") or [])
            verdict = {
                True: "<span class='ok'>pass</span>",
                False: "<span class='warn'>fail</span>",
                None: "unknown / n.a.",
            }[r.get("passed")]
            rationale = f"<p><i>{link_citations(m['rationale'])}</i></p>" if m.get("rationale") else ""
            ev_html.append(
                f"<div class='card'><b>{esc(r['evaluator_id'])}</b>: {verdict} score={esc(r.get('score'))} {cites}"
                f"{rationale}{'<ul>' + ded + '</ul>' if ded else ''}{'<ul>' + probs + '</ul>' if probs else ''}</div>"
            )
        cc_html = (
            "<span class='ok'>channels consistent</span>"
            if not any(cc.values())
            else f"<span class='warn'>tool calls without audit: {esc(cc['calls_without_audit'])}; "
            f"audit without call: {esc(cc['audit_without_call'])}</span>"
        )
        head = (
            f"<div class='card'><h2>{esc(t.task_id)}</h2><p>{esc(t.task.instruction)}</p>"
            f"<p>Agent <b>{esc(t.agent.architecture)}@{esc(t.agent.backbone_provider)}/{esc(t.agent.backbone_model)}</b>, "
            f"seed {esc(t.seed)}, status <b>{esc(t.status)}</b>, {t.usage.n_llm_calls} LLM calls, "
            f"{t.usage.input_tokens + t.usage.output_tokens} tokens. Cross-check: {cc_html}</p>"
            f"<p><b>Final message:</b> {esc(t.final_output.message or '—')}</p></div>"
        )
        body = (
            head
            + "<div class='grid'><div><div class='card'><h3>Timeline (agent trace)</h3>"
            + "".join(steps)
            + "</div></div><div><div class='card'><h3>Audit log (environment)</h3><table><tr><th>seq</th><th>tool</th>"
            f"<th>arguments</th><th>status</th><th>state</th></tr>{audit}</table></div><div class='card'><h3>State diff</h3>"
            f"<pre>{diff}</pre></div><h3>Evaluations</h3>{''.join(ev_html) or '<p>None yet.</p>'}</div></div>"
        )
        return page(f"{run_id} / {t.task_id}", body)

    if label_plan is not None and label_plan.exists() and labels is not None:
        from argus.server.labeling import create_app as create_label_app

        app.mount("/label", create_label_app(runs_dir, label_plan, labels, "labeller-1"))
    return app
