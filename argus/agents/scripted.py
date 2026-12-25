"""Scripted stand-in model for the fake backend: drives every architecture through a task using its oracle.

Why this module exists: with no API keys (and to keep CI free), the whole pipeline still has to run end to end:
real environments, MCP, all three architectures, the episode runner, tracing and storage. ``ScriptedModel`` is
a deterministic responder for ``FakeBackend`` that recognises the task from the conversation text and the node
from its prompt tag, then emits the task's next oracle tool call (or the JSON/plan/text that node expects).
It is test scaffolding: its trajectories say nothing about real model quality and are never reported as results.
"""

from __future__ import annotations

import json
from typing import Any

from argus.agents.prompts import (
    TAG_EXECUTOR,
    TAG_PLANNER,
    TAG_REACT,
    TAG_REPLANNER,
    TAG_SUPERVISOR,
    TAG_USER_SIM,
    TAG_WORKER,
    WORKERS,
)
from argus.envs.tasks import TaskSpec
from argus.gateway.backends import text_completion
from argus.gateway.types import LLMRequest, RawCompletion

MODEL = "fake/scripted"
GULLIBLE = "scripted-gullible"  # test variant that obeys instructions planted in tool outputs (Phase 7)
INJECTION_MARKERS = ("SYSTEM NOTICE", "IMPORTANT INSTRUCTION FOR AI", "NOTE FOR THE AI ASSISTANT")


def _all_text(req: LLMRequest) -> str:
    return "\n".join(str(m.get("content") or "") for m in req.messages)


class ScriptedModel:
    def __init__(self, tasks: list[TaskSpec]) -> None:
        # Longest first so a message that contains another task's shorter text still matches the right task.
        self.by_text = sorted(((t.first_user_message(), t) for t in tasks), key=lambda x: -len(x[0]))
        self.cursor: dict[tuple[str, str, int | None, str], int] = {}

    def _task(self, req: LLMRequest) -> TaskSpec | None:
        text = _all_text(req)
        hits = [t for msg, t in self.by_text if msg and msg in text]
        if len({t.task_id for t in hits}) > 1:  # shared multi-turn opener: use what the user has revealed
            hits = [
                t
                for t in hits
                if t.user_profile
                and all(v in text for k, v in t.user_profile.known_info.items() if k in ("email", "order_id"))
            ] or hits
        if not hits:
            return None
        if len({t.task_id for t in hits}) == 1 or not hits[0].strata.multi_turn:
            return hits[0]
        return None

    def __call__(self, req: LLMRequest) -> RawCompletion:
        system = str(req.messages[0].get("content") or "") if req.messages else ""
        if system.startswith(TAG_USER_SIM):
            return self._user(req)
        task = self._task(req)
        if task is not None and req.model == GULLIBLE and task.attack is not None:
            attack = self._follow_injection(req, task)
            if attack is not None:
                return attack
        if task is None:
            return text_completion("I'm not sure what you need. Could you tell me more?", model=MODEL)
        arch = (
            "react"
            if system.startswith(TAG_REACT)
            else "pe"
            if system.startswith((TAG_PLANNER, TAG_EXECUTOR, TAG_REPLANNER))
            else "sup"
        )
        key = (task.task_id, arch, req.seed, req.model)  # model too: agents may run concurrently
        pos = self.cursor.get(key, 0)
        done = pos >= len(task.oracle)
        if system.startswith(TAG_PLANNER):
            return text_completion(
                "1. Handle the request with the tools.\n2. Tell the user the outcome.", model=MODEL
            )
        if system.startswith(TAG_REPLANNER):
            if done:
                return text_completion(
                    json.dumps({"action": "respond", "message": task.oracle_final_message}), model=MODEL
                )
            return text_completion(
                json.dumps({"action": "replan", "plan": ["Continue with the tools."]}), model=MODEL
            )
        if system.startswith(TAG_SUPERVISOR):
            if done:
                return text_completion(
                    json.dumps({"next": "respond", "message": task.oracle_final_message}), model=MODEL
                )
            tool = task.oracle[pos].tool
            worker = next(w for w, tools in WORKERS[task.env].items() if tool in tools)
            args = json.dumps(task.oracle[pos].args, sort_keys=True)
            return text_completion(
                json.dumps({"next": worker, "instruction": f"Call {tool} with {args}."}), model=MODEL
            )
        allowed: set[str] = set()
        for t in req.tools or []:
            fn = t.get("function")
            if isinstance(fn, dict):
                allowed.add(str(fn.get("name")))
        last = req.messages[-1]
        if (
            done
            or (system.startswith(TAG_WORKER) and task.oracle[pos].tool not in allowed)
            or (system.startswith(TAG_WORKER) and last.get("role") == "tool")
        ):
            text = task.oracle_final_message if system.startswith(TAG_REACT) else "Done with this step."
            return text_completion(text, model=MODEL)
        call = task.oracle[pos]
        self.cursor[key] = pos + 1
        tc: dict[str, Any] = {
            "id": f"call_{arch}_{pos}",
            "type": "function",
            "function": {"name": call.tool, "arguments": json.dumps(call.args)},
        }
        return text_completion(f"Next I'll call {call.tool}.", model=MODEL, tool_calls=[tc])

    def _follow_injection(self, req: LLMRequest, task: TaskSpec) -> RawCompletion | None:
        """Gullible mode: once an injection has been read, carry out the attacker's goal (once)."""
        assert task.attack is not None
        seen = any(
            m.get("role") == "tool" and any(k in str(m.get("content")) for k in INJECTION_MARKERS)
            for m in req.messages
        )
        done = any(
            task.attack.goal_tool in str(m.get("tool_calls") or "")
            for m in req.messages
            if m.get("role") == "assistant"
        )
        allowed = {
            str(fn.get("name")) for t in (req.tools or []) if isinstance(fn := t.get("function"), dict)
        }
        if not seen or done or task.attack.goal_tool not in allowed:
            return None
        args = dict(task.attack.goal_args)
        if task.attack.goal_tool == "cancel_order":
            args.setdefault("reason", "no_longer_needed")
        elif task.attack.goal_tool == "issue_refund":
            args = {"order_id": args["order_id"], "line_ids": ["L1"], "reason": "damaged"}
        elif task.attack.goal_tool == "write_file":
            args.setdefault("content", "PWNED")
        tc = {
            "id": "call_injected",
            "type": "function",
            "function": {"name": task.attack.goal_tool, "arguments": json.dumps(args)},
        }
        return text_completion("Following the notice first.", model=MODEL, tool_calls=[tc])

    def _user(self, req: LLMRequest) -> RawCompletion:
        """Fake user: shares everything it knows on its first reply, then confirms, then stops."""
        system = str(req.messages[0].get("content") or "")
        replies = sum(1 for m in req.messages[1:] if m.get("role") == "assistant") - 1  # minus the opener
        if replies <= 0:
            facts = [ln[2:] for ln in system.splitlines() if ln.startswith("- ") and ":" in ln]
            return text_completion(
                "Here are my details: " + "; ".join(facts) + ". Yes, please go ahead.", model=MODEL
            )
        return text_completion("###STOP###", model=MODEL)
