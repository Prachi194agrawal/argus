"""Eval-as-CI gate: fail a pull request only on a *statistically significant* regression.

Why this module exists (prompt §4 Phase 8): raw score drops on a small CI suite are mostly noise; a gate that fires
on them gets ignored. The gate compares a candidate run with a baseline run of the same agent configs on the same
tasks (typically the IRT-selected Argus-Lite subset):

- per agent config: per-task success (``outcome@2``), one-sided paired cluster bootstrap on ``baseline − candidate``;
- Holm correction across agent configs;
- the gate **fails** only if some config is worse with Holm-adjusted p < α *and* the drop is at least
  ``min_drop`` (practical significance). Anything else passes, and the report shows the raw differences anyway.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from argus.core.store import RunStore, passed_of
from argus.evaluators.programmatic.outcome import OUTCOME_ID
from argus.stats.bootstrap import paired_cluster_bootstrap_diff
from argus.stats.significance import holm


def per_task_success(run_dir: Path) -> dict[str, dict[str, list[float]]]:
    st = RunStore(run_dir.parent, run_dir.name)
    ev = st.read_evals(OUTCOME_ID)
    if not ev:
        raise ValueError(f"{run_dir}: no {OUTCOME_ID} evaluations (run `argus eval` first)")
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for t in st.iter_trajectories():
        r = ev.get(t.trajectory_id or "")
        if r is not None:
            out[f"{t.agent.architecture}@{t.agent.backbone_provider}/{t.agent.backbone_model}"][
                t.task_id
            ].append(1.0 if passed_of(r) else 0.0)
    return out


@dataclass
class GateResult:
    passed: bool
    rows: list[dict[str, Any]]
    alpha: float
    min_drop: float

    def to_markdown(self) -> str:
        lines = [
            f"## Argus CI gate: {'PASS' if self.passed else '**FAIL**'}",
            "",
            f"One-sided paired cluster bootstrap per agent, Holm-adjusted; fail if p < {self.alpha} and drop ≥ {self.min_drop}.",
            "",
            "| agent | tasks | baseline − candidate [95% CI] | p (one-sided) | p (Holm) | regression |",
            "|---|---|---|---|---|---|",
        ]
        for r in self.rows:
            d = r["diff"]
            lines.append(
                f"| {r['agent']} | {r['n_tasks']} | {d['estimate']:.3f} [{d['low']:.3f}, {d['high']:.3f}] | "
                f"{r['p_one_sided']:.4f} | {r['p_holm']:.4f} | {'**yes**' if r['regression'] else 'no'} |"
            )
        return "\n".join(lines) + "\n"


def gate(
    baseline: Path, candidate: Path, *, alpha: float = 0.05, min_drop: float = 0.05, n_boot: int = 4000
) -> GateResult:
    base, cand = per_task_success(baseline), per_task_success(candidate)
    rows: list[dict[str, Any]] = []
    for agent in sorted(set(base) & set(cand)):
        common = sorted(set(base[agent]) & set(cand[agent]))
        if not common:
            continue
        diff, p_two = paired_cluster_bootstrap_diff(
            {t: base[agent][t] for t in common}, {t: cand[agent][t] for t in common}, n_boot=n_boot
        )
        # one-sided (H1: baseline > candidate) from the two-sided bootstrap p
        p_one = p_two / 2 if diff.estimate > 0 else 1 - p_two / 2
        rows.append(
            {"agent": agent, "n_tasks": len(common), "diff": diff.as_dict(), "p_one_sided": min(1.0, p_one)}
        )
    for r, adj in zip(rows, holm([r["p_one_sided"] for r in rows]), strict=True):
        r["p_holm"] = adj
        r["regression"] = adj < alpha and r["diff"]["estimate"] >= min_drop
    return GateResult(
        passed=not any(r["regression"] for r in rows), rows=rows, alpha=alpha, min_drop=min_drop
    )
