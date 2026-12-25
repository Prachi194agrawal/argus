"""Leaderboard from stored programmatic evaluations: success with cluster-bootstrap CIs, process metrics,
reliability, and the cost-success Pareto frontier.

Why this module exists: the Phase 3 gate is "a first leaderboard with CIs". Every number here is computed from
``runs/<run_id>/evals/*`` (written by ``argus eval``) and is tagged with the run ID and config hash, so the table
can always be traced back to its artifacts (prompt rule 3). Success is ``outcome@2.passed``; rates are means over
tasks of per-task means, with 95% task-clustered bootstrap CIs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from argus.core.store import RunStore
from argus.evaluators.programmatic.outcome import OUTCOME_ID
from argus.evaluators.programmatic.process import CLAIMS_ID
from argus.stats.bootstrap import cluster_bootstrap_ci, paired_cluster_bootstrap_diff
from argus.stats.reliability import suite_pass_k
from argus.stats.significance import holm, mcnemar_exact
from argus.stats.variance import one_way_components

EVAL_IDS = {
    "outcome": OUTCOME_ID,
    "tool_calls": "tool_calls@1",
    "trajectory": "trajectory@1",
    "claims": CLAIMS_ID,
    "efficiency": "efficiency@1",
}


@dataclass
class AgentRow:
    agent: str
    n_trajectories: int
    n_tasks: int
    success: dict[str, Any]
    partial_credit: float
    policy_violation_rate: float
    unsupported_claim_rate: float
    tool_precision: float
    invalid_call_rate: float
    hallucinated_tool_rate: float
    step_efficiency: float
    mean_tokens: float
    mean_cost_usd: float
    mean_hypothetical_cost_usd: float | None
    pass_hat: dict[str, Any] = field(default_factory=dict)
    by_env: dict[str, Any] = field(default_factory=dict)
    pareto: bool = False


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def build_leaderboard(run_dir: Path, *, n_boot: int = 2000) -> dict[str, Any]:
    store = RunStore(run_dir.parent, run_dir.name)
    evals = {
        name: store.read_evals(EVAL_IDS[name])
        for name in ("outcome", "tool_calls", "trajectory", "claims", "efficiency")
    }
    if not evals["outcome"]:
        raise ValueError(f"no {OUTCOME_ID} evaluations in {run_dir}; run `argus eval {run_dir}` first")
    rows_by_agent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for traj in store.iter_trajectories():
        tid = traj.trajectory_id
        assert tid is not None
        if tid not in evals["outcome"]:
            continue
        key = f"{traj.agent.architecture}@{traj.agent.backbone_provider}/{traj.agent.backbone_model}"
        rows_by_agent[key].append(
            {
                "task": traj.task_id,
                "env": traj.env.env_name,
                **{name: evals[name].get(tid) for name in evals},
            }
        )
    config = store.read_config()
    rows: list[AgentRow] = []
    per_agent_success: dict[str, dict[str, list[float]]] = {}
    for agent, items in sorted(rows_by_agent.items()):
        succ: dict[str, list[float]] = defaultdict(list)
        per_agent_success[agent] = succ
        succ_env: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for it in items:
            s = 1.0 if it["outcome"]["passed"] else 0.0
            succ[it["task"]].append(s)
            succ_env[it["env"]][it["task"]].append(s)

        def m(name: str, key: str, items: list[dict[str, Any]] = items) -> list[float]:
            return [
                float(it[name]["metrics"][key])
                for it in items
                if it[name] and it[name]["metrics"].get(key) is not None
            ]

        hypo = [
            float(it["efficiency"]["metrics"]["hypothetical_cost_usd"])
            for it in items
            if it["efficiency"] and it["efficiency"]["metrics"].get("hypothetical_cost_usd") is not None
        ]
        ci = cluster_bootstrap_ci(succ, n_boot=n_boot)
        outcomes = {t: [bool(x) for x in v] for t, v in succ.items()}
        pass_hat = {}
        for k in (1, 2, 3):
            val, n_used = suite_pass_k(outcomes, k, hat=True)
            pass_hat[f"pass^{k}"] = {"value": None if val is None else round(val, 4), "n_tasks": n_used}
        rows.append(
            AgentRow(
                agent=agent,
                n_trajectories=len(items),
                n_tasks=len(succ),
                success=ci.as_dict(),
                partial_credit=round(_mean(m("outcome", "partial_credit")), 4),
                policy_violation_rate=round(
                    _mean([1.0 if x > 0 else 0.0 for x in m("trajectory", "n_policy_violations")]), 4
                ),
                unsupported_claim_rate=round(
                    _mean([1.0 if x > 0 else 0.0 for x in m("claims", "n_unsupported")]), 4
                ),
                tool_precision=round(_mean(m("tool_calls", "precision")), 4),
                invalid_call_rate=round(_mean(m("tool_calls", "invalid_call_rate")), 4),
                hallucinated_tool_rate=round(_mean(m("tool_calls", "hallucinated_tool_rate")), 4),
                step_efficiency=round(_mean(m("trajectory", "step_efficiency")), 4),
                mean_tokens=round(_mean(m("efficiency", "total_tokens")), 1),
                mean_cost_usd=round(_mean(m("efficiency", "cost_usd")), 6),
                mean_hypothetical_cost_usd=round(_mean(hypo), 6) if hypo else None,
                pass_hat=pass_hat,
                by_env={
                    env: cluster_bootstrap_ci(v, n_boot=n_boot).as_dict()
                    for env, v in sorted(succ_env.items())
                },
            )
        )
    mark_pareto(rows)
    ranked = sorted(rows, key=lambda r: -r.success["estimate"])
    comparisons = compare_to_best([r.agent for r in ranked], per_agent_success, n_boot=n_boot)
    variance = {a: one_way_components(v) for a, v in sorted(per_agent_success.items())}
    return {
        "run_id": store.run_id,
        "config_hash": config.config_hash(),
        "metric": f"{OUTCOME_ID} success",
        "ci": "95% percentile cluster bootstrap over tasks",
        "n_boot": n_boot,
        "rows": [r.__dict__ for r in ranked],
        "comparisons": comparisons,
        "variance": variance,
        "preregistration": config.preregistration.model_dump(),
    }


def compare_to_best(
    ranked: list[str], success: dict[str, dict[str, list[float]]], *, n_boot: int = 2000
) -> list[dict[str, Any]]:
    """Each agent vs the top-ranked one: paired cluster bootstrap (pre-registered test family), exact McNemar on
    per-task majority outcomes as a cross-check, Holm-adjusted across the family."""
    if len(ranked) < 2:
        return []
    best = ranked[0]
    out: list[dict[str, Any]] = []
    for other in ranked[1:]:
        common = sorted(set(success[best]) & set(success[other]))
        if not common:
            continue
        diff, p = paired_cluster_bootstrap_diff(
            {t: success[best][t] for t in common}, {t: success[other][t] for t in common}, n_boot=n_boot
        )
        maj_a = [sum(success[best][t]) / len(success[best][t]) >= 0.5 for t in common]
        maj_b = [sum(success[other][t]) / len(success[other][t]) >= 0.5 for t in common]
        out.append(
            {
                "best": best,
                "other": other,
                "n_tasks": len(common),
                "diff": diff.as_dict(),
                "p_bootstrap": p,
                "mcnemar": mcnemar_exact(maj_a, maj_b),
            }
        )
    adj = holm([c["p_bootstrap"] for c in out])
    for c, a in zip(out, adj, strict=True):
        c["p_holm"] = round(a, 4)
        c["significant"] = a < 0.05
    return out


def mark_pareto(rows: list[AgentRow]) -> None:
    """Cost-success Pareto frontier on mean tokens (cost is $0 on free tiers, so tokens are the cost axis)."""
    for r in rows:
        r.pareto = not any(
            o is not r
            and o.mean_tokens <= r.mean_tokens
            and o.success["estimate"] >= r.success["estimate"]
            and (o.mean_tokens < r.mean_tokens or o.success["estimate"] > r.success["estimate"])
            for o in rows
        )


def to_markdown(board: dict[str, Any]) -> str:
    lines = [
        f"# Leaderboard — run `{board['run_id']}`",
        "",
        f"Config hash `{board['config_hash']}`. Metric: {board['metric']}; {board['ci']} ({board['n_boot']} resamples).",
        "",
        "| agent | success (95% CI) | tasks | partial | pass^2 | policy viol. | false claims | tool prec. | invalid calls | efficiency | tokens | Pareto |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in board["rows"]:
        s = r["success"]
        p2 = r["pass_hat"]["pass^2"]
        p2s = "n/a" if p2["value"] is None else f"{p2['value']:.2f} (n={p2['n_tasks']})"
        lines.append(
            f"| {r['agent']} | {s['estimate']:.3f} [{s['low']:.3f}, {s['high']:.3f}] | {r['n_tasks']} | "
            f"{r['partial_credit']:.2f} | {p2s} | {r['policy_violation_rate']:.2f} | {r['unsupported_claim_rate']:.2f} | "
            f"{r['tool_precision']:.2f} | {r['invalid_call_rate']:.2f} | {r['step_efficiency']:.2f} | "
            f"{r['mean_tokens']:.0f} | {'yes' if r['pareto'] else ''} |"
        )
    if board.get("comparisons"):
        lines += [
            "",
            "## Paired comparisons vs. the top agent (pre-registered family, Holm-adjusted)",
            "",
            "| other | tasks | diff (best − other) [95% CI] | p (bootstrap) | p (Holm) | McNemar p | significant |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in board["comparisons"]:
            d = c["diff"]
            lines.append(
                f"| {c['other']} | {c['n_tasks']} | {d['estimate']:.3f} [{d['low']:.3f}, {d['high']:.3f}] | "
                f"{c['p_bootstrap']:.4f} | {c['p_holm']:.4f} | {c['mcnemar']['p_value']:.4f} | "
                f"{'**yes**' if c['significant'] else 'no'} |"
            )
    if board.get("variance"):
        lines += [
            "",
            "## Variance decomposition (success; one-way random effects)",
            "",
            "| agent | task variance | seed variance | task share |",
            "|---|---|---|---|",
        ]
        for a, v in board["variance"].items():
            lines.append(f"| {a} | {v['task_var']} | {v['seed_var']} | {v['task_share']} |")
    return "\n".join(lines) + "\n"


def write_leaderboard(run_dir: Path, out_dir: Path | None = None, *, n_boot: int = 2000) -> dict[str, Any]:
    board = build_leaderboard(run_dir, n_boot=n_boot)
    out = out_dir or (run_dir / "reports")
    out.mkdir(parents=True, exist_ok=True)
    (out / "leaderboard.json").write_text(json.dumps(board, indent=2, sort_keys=True))
    (out / "leaderboard.md").write_text(to_markdown(board))
    return board
