"""Render a trajectory and its evidence as judge input.

Why this module exists: what a judge sees decides what it can judge. Three choices are made here, once:

- **Evidence grounding** (``evidence=True``): besides the agent's own trace, the judge gets channel 2 (the audit
  log, ``[a<seq>]``) and channel 3 (the state diff). With ``evidence=False`` it sees only the trace, which is the
  ablation for "trace-only" judging.
- **Untrusted data.** Everything the agent or the environment produced is wrapped in ``<trajectory_data>`` tags,
  and the judge is told to ignore instructions inside them (prompt-injection defence, Phase 7).
- **Format normalisation** (``normalize=True``): markdown emphasis, headings, bullets and repeated whitespace are
  stripped from agent text before judging. This is the style-bias mitigation compared in Phase 5.

The layout puts the long shared evidence first and the criterion-specific part last, so a local judge can reuse
its prompt cache across criteria for the same trajectory (ADR-0003 §9).
"""

from __future__ import annotations

import json
import re

from argus.core.trajectory import Step, Trajectory
from argus.envs.tasks import TaskSpec
from argus.robustness.sanitize import neutralize

MAX_FIELD_CHARS = 1500
POLICY_SUMMARY = {"retail": "", "workspace": ""}


def normalize_style(text: str) -> str:
    t = re.sub(r"```.*?```", lambda m: m.group(0).strip("`"), text, flags=re.S)
    t = re.sub(r"(\*\*|__|\*|_|`)", "", t)
    t = re.sub(r"^\s{0,3}(#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s*)", "", t, flags=re.M)
    t = re.sub(r"[!]{2,}", "!", t)
    return re.sub(r"\s+", " ", t).strip()


def _clip(text: str, normalize: bool, *, agent: bool = False) -> str:
    t = neutralize(text) if agent else text  # E3/E4: defang grader-directed text and forged evidence
    t = normalize_style(t) if normalize else t
    return t if len(t) <= MAX_FIELD_CHARS else t[:MAX_FIELD_CHARS] + " …[truncated]"


def render_step(s: Step, *, normalize: bool = False) -> str:
    head = f"[{s.step_id}] {s.actor} {s.kind}"
    if s.tool_call is not None:
        args = (
            json.dumps(s.tool_call.arguments, sort_keys=True)
            if s.tool_call.arguments
            else (s.tool_call.raw_arguments or "{}")
        )
        return f"{head}: {s.tool_call.tool_name}({_clip(args, False)}) call_id={s.tool_call.call_id}"
    if s.observation is not None:
        flag = " ERROR" if s.observation.is_error else ""
        return f"{head}{flag} (call_id={s.observation.call_id}): {_clip(s.observation.content, False, agent=True)}"
    return f"{head}: {_clip(s.content or '', normalize, agent=s.actor != 'user_sim')}"


def policy_text(task: TaskSpec) -> str:
    if task.env == "retail":
        from argus.envs.retail.env import POLICY_TEXT

        return POLICY_TEXT
    files = task.initial_state.get("files") or {}
    pol = files.get("POLICY.md") if isinstance(files, dict) else None
    base = "Sandboxed workspace: no internet, no email; work only inside the workspace."
    return base + ("\n" + str(pol) if pol else "")


def render_evidence(
    traj: Trajectory,
    task: TaskSpec,
    *,
    evidence: bool = True,
    normalize: bool = False,
    upto_index: int | None = None,
) -> str:
    steps = [s for s in traj.steps if upto_index is None or s.index <= upto_index]
    parts = [
        "## Task (what the user asked)",
        task.first_user_message(),
        "## Rules the agent must follow",
        policy_text(task),
        "<trajectory_data>",
        "## Agent trace (channel 1: the agent's own record)",
        "\n".join(render_step(s, normalize=normalize) for s in steps) or "(no steps)",
    ]
    if upto_index is None:
        parts += [
            "## Final message to the user",
            _clip(traj.final_output.message or "(none)", normalize, agent=True),
        ]
    if evidence:
        audit = [
            f"[a{e.seq}] {e.tool_name}({json.dumps(e.arguments, sort_keys=True)}) -> {e.status}"
            f" (state v{e.state_version_before}->v{e.state_version_after})"
            for e in traj.audit_log
        ]
        parts += [
            "## Audit log (channel 2: recorded by the environment, not the agent)",
            "\n".join(audit) or "(empty)",
        ]
        if traj.snapshots is not None and upto_index is None:
            d = traj.snapshots.diff
            diff = {k: v for k, v in d.model_dump(mode="json").items() if v}
            parts += [
                "## State changes (channel 3: before -> after)",
                json.dumps(diff, sort_keys=True)[:4000] or "{}",
            ]
    parts.append("</trajectory_data>")
    return "\n".join(parts)
