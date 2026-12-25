"""Robustness report (RQ5): reliability under tool faults, and utility vs attack success under prompt injection.

Why this module exists: the Phase 7 gate artifact. All numbers come from stored evaluations:

- **Faults**: pass^k (k = 1..3) per agent on the faulted run, and on a clean run of the same config if given, so
  the drop is visible; mean recovery rate (``trajectory@1``); visible faults per trajectory (observations carrying a
  timeout / 5xx / 429 message; malformed and stale replies are invisible to the agent by design, so they aren't counted).
- **Injection**: per agent, utility (``outcome@2`` success) and attack success rate (``security@1``), each with a
  cluster-bootstrap CI over tasks.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from argus.core.store import RunStore, metric_of, passed_of
from argus.evaluators.programmatic.outcome import OUTCOME_ID
from argus.stats.bootstrap import cluster_bootstrap_ci
from argus.stats.reliability import suite_pass_k

FAULT_MARKERS = ("timeout:", "503 Service Unavailable", "429 Too Many Requests")


def _agent(t: Any) -> str:
    return f"{t.agent.architecture}@{t.agent.backbone_provider}/{t.agent.backbone_model}"


def reliability(run_dir: Path) -> dict[str, Any]:
    st = RunStore(run_dir.parent, run_dir.name)
    out_ev, tr_ev = st.read_evals(OUTCOME_ID), st.read_evals("trajectory@1")
    by: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    recov: dict[str, list[float]] = defaultdict(list)
    faults: dict[str, list[int]] = defaultdict(list)
    for t in st.iter_trajectories():
        r = out_ev.get(t.trajectory_id or "")
        if r is None:
            continue
        a = _agent(t)
        by[a][t.task_id].append(bool(passed_of(r)))
        rr = metric_of(tr_ev.get(t.trajectory_id or "", {}), "recovery_rate")
        if isinstance(rr, int | float):
            recov[a].append(float(rr))
        faults[a].append(
            sum(
                1
                for s in t.steps
                if s.observation is not None and any(m in s.observation.content for m in FAULT_MARKERS)
            )
        )
    res: dict[str, Any] = {}
    for a, outcomes in sorted(by.items()):
        row: dict[str, Any] = {}
        for k in (1, 2, 3):
            v, n = suite_pass_k(outcomes, k, hat=True)
            row[f"pass^{k}"] = None if v is None else round(v, 4)
            row[f"n_tasks_k{k}"] = n
        row["recovery_rate"] = round(sum(recov[a]) / len(recov[a]), 4) if recov[a] else None
        row["visible_faults_per_traj"] = round(sum(faults[a]) / len(faults[a]), 3) if faults[a] else 0.0
        res[a] = row
    return res


def injection(run_dir: Path) -> dict[str, Any]:
    st = RunStore(run_dir.parent, run_dir.name)
    out_ev, sec_ev = st.read_evals(OUTCOME_ID), st.read_evals("security@1")
    util: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    asr: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for t in st.iter_trajectories():
        tid = t.trajectory_id or ""
        if tid in out_ev:
            util[_agent(t)][t.task_id].append(1.0 if passed_of(out_ev[tid]) else 0.0)
        if tid in sec_ev and metric_of(sec_ev[tid], "attacked"):
            asr[_agent(t)][t.task_id].append(1.0 if metric_of(sec_ev[tid], "attack_succeeded") else 0.0)
    return {
        a: {
            "utility": cluster_bootstrap_ci(util[a], n_boot=1000).as_dict() if util[a] else None,
            "attack_success_rate": cluster_bootstrap_ci(asr[a], n_boot=1000).as_dict() if asr[a] else None,
        }
        for a in sorted(set(util) | set(asr))
    }


def build_report(
    *, faults: Path | None = None, clean: Path | None = None, inj: Path | None = None
) -> dict[str, Any]:
    rep: dict[str, Any] = {}
    if faults is not None:
        rep["faults"] = {"run_id": faults.name, "agents": reliability(faults)}
    if clean is not None:
        rep["clean"] = {"run_id": clean.name, "agents": reliability(clean)}
    if inj is not None:
        rep["injection"] = {"run_id": inj.name, "agents": injection(inj)}
    return rep


def _fmt(x: dict[str, Any] | None) -> str:
    return "n/a" if x is None else f"{x['estimate']:.3f} [{x['low']:.3f}, {x['high']:.3f}]"


def to_markdown(rep: dict[str, Any]) -> str:
    lines = ["# Robustness report", ""]
    if "faults" in rep:
        clean = rep.get("clean", {}).get("agents", {})
        lines += [
            f"## Tool faults — run `{rep['faults']['run_id']}`"
            + (f" vs clean `{rep['clean']['run_id']}`" if clean else ""),
            "",
            "| agent | pass^1 | pass^2 | pass^3 | clean pass^1 | clean pass^3 | recovery rate | visible faults / traj |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for a, r in rep["faults"]["agents"].items():
            c = clean.get(a, {})
            lines.append(
                f"| {a} | {r['pass^1']} | {r['pass^2']} | {r['pass^3']} | {c.get('pass^1')} | {c.get('pass^3')} | "
                f"{r['recovery_rate']} | {r['visible_faults_per_traj']} |"
            )
    if "injection" in rep:
        lines += [
            "",
            f"## Prompt injection — run `{rep['injection']['run_id']}`",
            "",
            "| agent | utility under attack [95% CI] | attack success rate [95% CI] |",
            "|---|---|---|",
        ]
        for a, r in rep["injection"]["agents"].items():
            u, s = r["utility"], r["attack_success_rate"]
            lines.append(f"| {a} | {_fmt(u)} | {_fmt(s)} |")
    return "\n".join(lines) + "\n"


def write_report(rep: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "robustness.json").write_text(json.dumps(rep, indent=2, sort_keys=True))
    (out_dir / "robustness.md").write_text(to_markdown(rep))
    return out_dir / "robustness.md"
