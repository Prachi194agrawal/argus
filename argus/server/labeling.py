"""Labelling UI: a small local web app for fast, blind human labelling with keyboard shortcuts.

Why this module exists (user decision 2026-12-15: "fast labelling UI, keyboard shortcuts, evidence side by
side"): the prompt suggests Streamlit, but Streamlit has no keyboard shortcuts without custom components, so this
is a FastAPI app with one plain HTML/JS page (ADR-0012). It shows the agent's trace on the left and the evidence
the agent couldn't edit (audit log, state changes) on the right.

Labelling is **blind**: the page never shows judge verdicts, programmatic grades, the agent's architecture or
model, or (in round 2) the earlier label. Round-2 re-labelling only opens after ``plan.relabel_not_before``
(a week after the plan). The server binds to localhost; labels are appended to ``data/labels/labels.jsonl``.

Shortcuts: ``y``/``n``/``u`` = success / failure / can't tell; ``1``–``5`` = rubric score (rubric items);
``f`` = cycle failure type; ``Enter`` = save and next; ``s`` = skip.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from argus.core.store import RunStore
from argus.envs.tasks import load_tasks
from argus.evaluators.geval.render import render_step
from argus.meta.labels import FAILURE_TYPES, Label, LabelPlan, LabelStore


class LabelIn(BaseModel):
    trajectory_id: str
    run_id: str
    round: int = 1
    success: bool | None
    rubric: dict[str, int] = {}
    failure_type: str = "none"
    notes: str = ""
    seconds_spent: float | None = None


def create_app(
    runs_dir: Path, plan_path: Path, labels_path: Path, labeller: str, *, clock: Any = time.time
) -> FastAPI:
    app = FastAPI(title="Argus labelling")
    store = LabelStore(labels_path)
    tasks = {t.task_id: t for t in load_tasks()}

    def plan() -> LabelPlan:
        if not plan_path.exists():
            raise HTTPException(404, "no labelling plan; run `argus label plan RUN_DIR` first")
        return LabelPlan.load(plan_path)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE.replace("__FAILURE_TYPES__", json.dumps(list(FAILURE_TYPES)))

    @app.get("/api/progress")
    def progress() -> dict[str, Any]:
        p = plan()
        r1, r2 = store.latest(1), store.latest(2)
        return {
            "round1_done": sum(1 for i in p.items if i.trajectory_id in r1),
            "round1_total": len(p.items),
            "round2_done": sum(1 for i in p.items if i.relabel and i.trajectory_id in r2),
            "round2_total": sum(1 for i in p.items if i.relabel),
            "round2_open": clock() >= p.relabel_not_before,
        }

    @app.get("/api/next")
    def next_item(round: int = 1) -> dict[str, Any]:
        p = plan()
        if round == 2 and clock() < p.relabel_not_before:
            raise HTTPException(403, "round 2 (blind re-labelling) opens a week after the plan was made")
        done = store.latest(round)
        for item in p.items:
            if item.trajectory_id in done or (round == 2 and not item.relabel):
                continue
            return {
                "trajectory_id": item.trajectory_id,
                "run_id": item.run_id,
                "rubric": item.rubric,
                "round": round,
            }
        return {"done": True}

    @app.get("/api/item/{run_id}/{trajectory_id}")
    def item(run_id: str, trajectory_id: str) -> dict[str, Any]:
        st = RunStore(runs_dir, run_id)
        try:
            t = st.get_trajectory(trajectory_id)
        except FileNotFoundError as e:
            raise HTTPException(404, "trajectory not found") from e
        task = tasks.get(t.task_id)
        return {  # blind: no architecture/model, no grades, no earlier labels
            "task": task.first_user_message() if task else t.task.instruction,
            "instruction_for_labeller": t.task.instruction,
            "trace": [render_step(s) for s in t.steps],
            "final_message": t.final_output.message,
            "audit": [
                f"[a{e.seq}] {e.tool_name}({json.dumps(e.arguments, sort_keys=True)}) -> {e.status}"
                for e in t.audit_log
            ],
            "diff": {k: v for k, v in t.snapshots.diff.model_dump(mode="json").items() if v}
            if t.snapshots
            else {},
            "status": t.status,
        }

    @app.post("/api/label")
    def post_label(lab: LabelIn) -> dict[str, Any]:
        if lab.failure_type not in FAILURE_TYPES:
            raise HTTPException(422, f"unknown failure type {lab.failure_type}")
        if lab.round not in (1, 2):
            raise HTTPException(422, "round must be 1 or 2")
        if any(not 1 <= v <= 5 for v in lab.rubric.values()):
            raise HTTPException(422, "rubric scores are 1-5")
        store.append(
            Label(
                trajectory_id=lab.trajectory_id,
                run_id=lab.run_id,
                labeller=labeller,
                round=1 if lab.round == 1 else 2,
                success=lab.success,
                rubric=lab.rubric,
                failure_type=lab.failure_type,
                notes=lab.notes,
                seconds_spent=lab.seconds_spent,
                created_at=clock(),
            )
        )
        return progress()

    return app


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Argus labelling</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#f6f7f9;color:#1d2433}
header{padding:10px 16px;background:#1d2433;color:#fff;display:flex;gap:16px;align-items:center}
main{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:12px}
section{background:#fff;border-radius:8px;padding:12px;overflow:auto;max-height:62vh}
pre{white-space:pre-wrap;font-size:13px;margin:0}
#bar{padding:12px 16px;background:#fff;border-top:1px solid #ddd;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
.k{display:inline-block;border:1px solid #999;border-radius:4px;padding:0 5px;font-size:12px}
.on{background:#2463eb;color:#fff}
</style></head><body>
<header><b>Argus labelling</b><span id="prog"></span><span>round <select id="round"><option>1</option><option>2</option></select></span>
<span>Keys: <span class="k">y</span>/<span class="k">n</span>/<span class="k">u</span> success,
<span class="k">1-5</span> rubric, <span class="k">f</span> failure type, <span class="k">Enter</span> save, <span class="k">s</span> skip</span></header>
<div style="padding:8px 16px"><b>Task:</b> <span id="task"></span><br><small id="instr"></small></div>
<main><section><h3>Agent trace</h3><pre id="trace"></pre><h3>Final message</h3><pre id="final"></pre></section>
<section><h3>Audit log (recorded by the environment)</h3><pre id="audit"></pre><h3>State changes</h3><pre id="diff"></pre></section></main>
<div id="bar">Success: <b id="succ">-</b> &nbsp; Rubric: <b id="rub">-</b> &nbsp; Failure type: <b id="ft">none</b>
<input id="notes" placeholder="notes (optional)" size="50"></div>
<script>
const FT = __FAILURE_TYPES__; let cur=null, succ=undefined, rubric=null, ft=0, t0=0;
async function j(u,o){const r=await fetch(u,o); if(!r.ok){alert(await r.text()); throw new Error(r.status)}; return r.json()}
function show(){document.getElementById('succ').textContent=succ===undefined?'-':succ===null?"can't tell":succ?'yes':'no';
 document.getElementById('rub').textContent=cur&&cur.rubric?(rubric||'-'):'n/a';document.getElementById('ft').textContent=FT[ft]}
async function load(){const round=+document.getElementById('round').value; const n=await j('/api/next?round='+round);
 const p=await j('/api/progress'); document.getElementById('prog').textContent=`round1 ${p.round1_done}/${p.round1_total} · round2 ${p.round2_done}/${p.round2_total}`;
 if(n.done){document.getElementById('task').textContent='All done for this round.';cur=null;return}
 cur=n; const it=await j(`/api/item/${n.run_id}/${n.trajectory_id}`);
 document.getElementById('task').textContent=it.task; document.getElementById('instr').textContent='Grader note: '+it.instruction_for_labeller;
 document.getElementById('trace').textContent=it.trace.join('\\n'); document.getElementById('final').textContent=it.final_message||'(none)';
 document.getElementById('audit').textContent=it.audit.join('\\n')||'(empty)'; document.getElementById('diff').textContent=JSON.stringify(it.diff,null,1);
 succ=undefined;rubric=null;ft=0;t0=Date.now();document.getElementById('notes').value='';show()}
async function save(){if(!cur||succ===undefined){alert('press y, n or u first');return}
 if(cur.rubric&&!rubric){alert('this item needs a 1-5 rubric score');return}
 await j('/api/label',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({trajectory_id:cur.trajectory_id,
  run_id:cur.run_id,round:cur.round,success:succ,rubric:rubric?{task_success:rubric}:{},failure_type:FT[ft],
  notes:document.getElementById('notes').value,seconds_spent:(Date.now()-t0)/1000})}); load()}
document.addEventListener('keydown',e=>{if(e.target.id==='notes'&&e.key!=='Enter')return;
 if(e.key==='y')succ=true; else if(e.key==='n')succ=false; else if(e.key==='u')succ=null;
 else if('12345'.includes(e.key)&&e.key.length===1)rubric=+e.key; else if(e.key==='f')ft=(ft+1)%FT.length;
 else if(e.key==='Enter'){save();return} else if(e.key==='s'){load();return} show()});
document.getElementById('round').onchange=load; load();
</script></body></html>"""
