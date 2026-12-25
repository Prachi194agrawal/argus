"""Experiment report (Markdown + HTML) assembled from a run's stored artifacts only.

Why this module exists (prompt §4 Phase 8, rule 3): every number in a report must come from ``runs/<run_id>/``
with its config hash. This module never computes a result itself. It reads ``config.yaml``, the leaderboard,
judge costs, judge reliability and robustness JSON that other commands wrote (building the leaderboard if
evaluations exist), plus the run's cost totals, and renders them. Anything missing renders as ``TBD``.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from argus.core.store import RunStore
from argus.reporting.leaderboard import to_markdown as leaderboard_md
from argus.reporting.leaderboard import write_leaderboard


def _load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def build_report(run_dir: Path, *, n_boot: int = 2000) -> str:
    store = RunStore(run_dir.parent, run_dir.name)
    cfg = store.read_config()
    reports = run_dir / "reports"
    board = _load(reports / "leaderboard.json")
    if board is None:
        try:
            board = write_leaderboard(run_dir, n_boot=n_boot)
        except ValueError:
            board = None
    costs = _load(reports / "judge_costs.json")
    reliability = reports / "judge_reliability.md"
    robustness = _load(reports / "robustness.json")
    metrics = _load(run_dir / "metrics.json") or {}
    pre = cfg.preregistration
    scripted = bool(cfg.agents) and all(a.backbone.provider == "fake" for a in cfg.agents)
    banner = (
        ["> **Scripted test models only: this run checks the pipeline. Its numbers are not results.**", ""]
        if scripted
        else []
    )
    lines = [
        f"# Experiment report: `{store.run_id}`",
        "",
        *banner,
        f"- Config hash: `{cfg.config_hash()}`",
        f"- Description: {cfg.description or '—'}",
        f"- Agents: {', '.join(a.key() for a in cfg.agents) or '—'}",
        f"- Seeds: {cfg.seeds}"
        + (f" + {cfg.extra_seeds.seeds} on {cfg.extra_seeds.n_tasks} tasks" if cfg.extra_seeds else ""),
        "",
        "## Pre-registration",
        "",
        f"- Primary metric: **{pre.primary_metric}**",
        f"- Comparison: {pre.comparison}",
        f"- Test: `{pre.test}` at α = {pre.alpha}"
        + (f"; minimum detectable effect {pre.min_detectable_effect}" if pre.min_detectable_effect else ""),
        "- Everything not listed here is **exploratory**.",
        "",
    ]
    lines += [leaderboard_md(board) if board else "## Leaderboard\n\nTBD (run `argus eval` first).\n"]
    lines += ["## Run bookkeeping", ""]
    if metrics.get("agents"):
        lines += [
            "| agent | trajectories | statuses | mean LLM calls | mean tokens | cost (USD) |",
            "|---|---|---|---|---|---|",
        ]
        for a, m in metrics["agents"].items():
            lines.append(
                f"| {a} | {m['n']} | {m['status']} | {m['mean_llm_calls']} | {m['mean_tokens']} | {m['total_cost_usd']} |"
            )
    else:
        lines.append("TBD")
    lines += ["", "## Judges", ""]
    if costs and costs.get("judges"):
        lines += [
            "| judge | judged | calls / traj | tokens in / traj | pass rate | Unknown | invalid |",
            "|---|---|---|---|---|---|---|",
        ]
        for j, c in costs["judges"].items():
            lines.append(
                f"| {j} | {c['judged_trajectories']} | {c.get('mean_judge_calls', 'TBD')} | "
                f"{c.get('mean_judge_input_tokens', 'TBD')} | {c['pass_rate']} | {c['unknown_rate']} | {c['invalid_rate']} |"
            )
    else:
        lines.append("TBD (run `argus judge`).")
    lines += [
        "",
        reliability.read_text()
        if reliability.exists()
        else "## Judge reliability\n\nTBD (run `argus meta`).",
        "",
    ]
    if robustness:
        from argus.robustness.report import to_markdown as rob_md

        lines.append(rob_md(robustness))
    lines += ["", f"_Generated from `runs/{store.run_id}`; every number above is read from that directory._"]
    return "\n".join(lines) + "\n"


def to_html(markdown: str, title: str) -> str:
    """Small, dependency-free Markdown subset → HTML (headings, tables, lists, code, bold, blockquotes)."""
    out, in_table, in_list = [], False, False
    for raw in markdown.splitlines():
        line = html.escape(raw)
        line = _inline(line)
        if raw.startswith("|"):
            cells = [c.strip() for c in raw.strip().strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            if not in_table:
                out.append("<table>")
                in_table = True
                out.append("<tr>" + "".join(f"<th>{_inline(html.escape(c))}</th>" for c in cells) + "</tr>")
            else:
                out.append("<tr>" + "".join(f"<td>{_inline(html.escape(c))}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            out.append("</table>")
            in_table = False
        if raw.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{line[2:]}</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if raw.startswith("#"):
            level = len(raw) - len(raw.lstrip("#"))
            out.append(f"<h{level}>{line[level:].strip()}</h{level}>")
        elif raw.startswith("> "):
            out.append(f"<blockquote>{line[5:]}</blockquote>")
        elif raw.strip():
            out.append(f"<p>{line}</p>")
    if in_table:
        out.append("</table>")
    if in_list:
        out.append("</ul>")
    style = (
        "body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1d2433}"
        "table{border-collapse:collapse;margin:1rem 0;font-size:14px}td,th{border:1px solid #ccd;padding:4px 8px}"
        "th{background:#eef}code{background:#f3f3f6;padding:0 3px}blockquote{background:#fff4e5;padding:8px;margin:0}"
    )
    return f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{style}</style></head><body>{''.join(out)}</body></html>"


def _inline(s: str) -> str:
    import re

    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)


def write_report(run_dir: Path, *, n_boot: int = 2000) -> Path:
    md = build_report(run_dir, n_boot=n_boot)
    out = run_dir / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(md)
    (out / "report.html").write_text(to_html(md, f"Argus report {run_dir.name}"))
    return out / "report.md"
