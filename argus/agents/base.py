"""Shared agent plumbing: the MCP toolbox, the conversation with the (simulated) user, and the step budget.

Why this module exists: the three architectures must differ *only* in how they think, not in how they call
tools or talk to the user, or comparisons between them would be unfair. Everything they share lives here:

- ``ToolBox`` calls environment tools over MCP (the agent never holds the environment object) inside an
  ``execute_tool`` span, and passes the call ID in MCP ``_meta`` so the audit log can be lined up with the trace.
- ``Conversation`` sends the agent's messages to the simulated user (multi-turn tasks) or ends the episode
  (single-turn tasks).
- ``AgentContext.llm`` is the only way agents reach a model: through the gateway, as ``agent_backbone``, at
  temperature 0 with the trial seed, counted against ``max_steps``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

from mcp import Client
from pydantic import JsonValue

from argus.core.config import ModelRef
from argus.envs.base import CALL_ID_META_KEY
from argus.envs.tasks import TaskSpec
from argus.gateway.client import Gateway
from argus.gateway.types import LLMRequest, LLMResponse, TextStepKind
from argus.tracing.instrument import AgentTracer

logging.getLogger("mcp").setLevel(logging.CRITICAL)  # tool errors are expected data here, not log noise

MAX_TOOL_OUTPUT_CHARS = 6000
STOP_TOKEN = "###STOP###"
MAX_USER_TURNS = 8


class MaxStepsReached(Exception):
    """The agent used up its LLM-call budget for this episode."""


class ToolBox:
    def __init__(self, client: Client, tracer: AgentTracer) -> None:
        self.client = client
        self.tracer = tracer
        self._specs: list[dict[str, JsonValue]] | None = None
        self.n_calls = 0

    async def specs(self, only: list[str] | None = None) -> list[dict[str, JsonValue]]:
        """OpenAI-style function specs, built from the MCP tool list (optionally restricted)."""
        if self._specs is None:
            tools = (await self.client.list_tools()).tools
            self._specs = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description or "",
                        "parameters": t.input_schema,
                    },
                }
                for t in sorted(tools, key=lambda t: t.name)
            ]
        if only is None:
            return list(self._specs)
        return [s for s in self._specs if isinstance(s["function"], dict) and s["function"]["name"] in only]

    async def describe(self, only: list[str] | None = None) -> str:
        lines = []
        for s in await self.specs(only):
            fn = s["function"]
            assert isinstance(fn, dict)
            params = fn.get("parameters") or {}
            raw_props = params.get("properties") if isinstance(params, dict) else None
            props = ", ".join(sorted(raw_props)) if isinstance(raw_props, dict) else ""
            lines.append(
                f"- {fn['name']}({props}): {str(fn.get('description', '')).splitlines()[0] if fn.get('description') else ''}"
            )
        return "\n".join(lines)

    def reject(self, name: str, call_id: str, raw_arguments: str, *, actor: str | None = None) -> str:
        """Record a call the agent emitted but that never reached the tool (e.g. invalid JSON arguments).

        It shows up in the trace as a failed tool span (so the agent's view is complete) but not in the
        environment's audit log, because the tool never ran.
        """
        msg = f"invalid JSON arguments for {name}: {raw_arguments[:200]}"
        with self.tracer.execute_tool(name or "unknown", call_id, {}, actor=actor) as span:
            span.set_error(msg, "invalid_arguments")
        return msg

    async def call(
        self,
        name: str,
        arguments: dict[str, Any],
        call_id: str,
        *,
        actor: str | None = None,
        allowed: list[str] | None = None,
    ) -> tuple[str, bool]:
        """Run a tool; returns (text shown to the model, is_error). Never raises for tool-level failures."""
        self.n_calls += 1
        with self.tracer.execute_tool(name, call_id, arguments, actor=actor) as span:
            if allowed is not None and name not in allowed:
                msg = f"tool {name} is not available to you"
                span.set_error(msg, "not_allowed")
                return msg, True
            meta: Any = {CALL_ID_META_KEY: call_id}  # RequestParamsMeta is a TypedDict; our key is custom
            result = await self.client.call_tool(name, arguments, meta=meta)
            text = "\n".join(getattr(c, "text", "") for c in result.content)[:MAX_TOOL_OUTPUT_CHARS]
            if result.is_error:
                span.set_error(text, "tool_error")
            else:
                span.set_result(text)
            return text, bool(result.is_error)


class Conversation:
    """The other side of the chat. Single-turn: the first agent message ends the episode."""

    def __init__(
        self,
        task: TaskSpec,
        gateway: Gateway | None,
        user_model: ModelRef | None,
        seed: int,
        tracer: AgentTracer,
    ) -> None:
        self.task = task
        self.gateway = gateway
        self.user_model = user_model
        self.seed = seed
        self.tracer = tracer
        self.multi_turn = task.strata.multi_turn and task.user_profile is not None
        self.transcript: list[tuple[str, str]] = [("user", task.first_user_message())]
        self.turns = 0

    def opener(self) -> str:
        return self.task.first_user_message()

    async def send(self, agent_message: str) -> str | None:
        """Deliver the agent's message; return the user's reply, or None if the conversation is over."""
        self.transcript.append(("agent", agent_message))
        if not self.multi_turn or self.turns >= MAX_USER_TURNS:
            return None
        if self.gateway is None or self.user_model is None:
            raise ValueError("multi-turn task needs a user_sim model")
        from argus.agents.prompts import user_sim_system

        profile = self.task.user_profile
        assert profile is not None
        msgs: list[dict[str, JsonValue]] = [
            {"role": "system", "content": user_sim_system(profile.persona, profile.goal, profile.known_info)}
        ]
        for who, text in self.transcript:  # roles are mirrored: the agent is the "user" of the simulator
            msgs.append({"role": "assistant" if who == "user" else "user", "content": text})
        resp = await self.gateway.complete(
            LLMRequest(
                provider=self.user_model.provider,
                model=self.user_model.model,
                role="user_sim",
                messages=msgs,
                temperature=0.0,
                seed=self.seed,
                max_tokens=200,
                actor="user_sim",
                text_step_kind="message",
            )
        )
        reply = (resp.text or "").strip()
        self.turns += 1
        if not reply or STOP_TOKEN in reply:
            return None
        self.transcript.append(("user", reply))
        return reply


@dataclass
class AgentContext:
    task: TaskSpec
    gateway: Gateway
    backbone: ModelRef
    toolbox: ToolBox
    tracer: AgentTracer
    conversation: Conversation
    seed: int
    max_steps: int
    llm_calls: int = 0
    notes: dict[str, Any] = field(default_factory=dict)

    async def llm(
        self,
        messages: list[dict[str, JsonValue]],
        *,
        tools: list[dict[str, JsonValue]] | None = None,
        text_step_kind: TextStepKind | None = None,
        actor: str | None = None,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        if self.llm_calls >= self.max_steps:
            raise MaxStepsReached(f"used {self.llm_calls} of {self.max_steps} LLM calls")
        self.llm_calls += 1
        return await self.gateway.complete(
            LLMRequest(
                provider=self.backbone.provider,
                model=self.backbone.model,
                role="agent_backbone",
                messages=messages,
                temperature=0.0,
                seed=self.seed,
                max_tokens=max_tokens,
                tools=tools or None,
                actor=actor,
                text_step_kind=text_step_kind,
            )
        )


@dataclass
class AgentResult:
    final_message: str | None


class Agent(Protocol):
    architecture: str

    async def run(self, ctx: AgentContext) -> AgentResult: ...


def parse_tool_call(tc: dict[str, Any], index: int) -> tuple[str, str, dict[str, Any] | None, str]:
    """(call_id, name, parsed args or None if invalid JSON, raw arguments)."""
    fn = tc.get("function") or {}
    name = str(fn.get("name") or "")
    raw = fn.get("arguments")
    call_id = str(tc.get("id") or f"call_{index}")
    if isinstance(raw, dict):
        return call_id, name, raw, json.dumps(raw)
    try:
        parsed = json.loads(raw) if raw else {}
    except (json.JSONDecodeError, TypeError):
        return call_id, name, None, str(raw)
    return call_id, name, parsed if isinstance(parsed, dict) else None, str(raw)


async def tool_loop(
    ctx: AgentContext,
    messages: list[dict[str, JsonValue]],
    *,
    tools: list[dict[str, JsonValue]],
    allowed: list[str] | None = None,
    actor: str | None = None,
    max_rounds: int = 12,
    final_kind: TextStepKind | None = None,
) -> str:
    """Call the model; run any tool calls; repeat until it answers in plain text. Returns that text."""
    for _ in range(max_rounds):
        resp = await ctx.llm(messages, tools=tools, actor=actor, text_step_kind=final_kind)
        choice = resp.choices[0]
        assistant: dict[str, JsonValue] = {"role": "assistant", "content": choice.text or ""}
        if choice.tool_calls:
            assistant["tool_calls"] = list(choice.tool_calls)
        messages.append(assistant)
        if not choice.tool_calls:
            return choice.text or ""
        for i, tc in enumerate(choice.tool_calls):
            assert isinstance(tc, dict)
            call_id, name, args, raw = parse_tool_call(tc, ctx.toolbox.n_calls + i)
            if args is None:
                text = ctx.toolbox.reject(name, call_id, raw, actor=actor)
            else:
                text, _ = await ctx.toolbox.call(name, args, call_id, actor=actor, allowed=allowed)
            messages.append({"role": "tool", "tool_call_id": call_id, "content": text})
    return "I stopped because I reached the tool-round limit for this step."
