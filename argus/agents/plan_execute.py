"""Plan-and-Execute agent built as an explicit LangGraph ``StateGraph`` (langgraph 1.3.3).

Why this module exists: architecture 2 of 3. A planner writes a numbered plan, an executor carries out one
step at a time with tools, and a replanner decides to continue, replace the remaining plan, or answer the
user. The graph is hand-built (no deprecated prebuilt agents, ADR-0001), and LangGraph does orchestration only:
every model call still goes through the Argus gateway.

Steps in the trajectory: planner output is recorded as a ``plan`` step, executor and replanner text as
``thought`` steps, and the message sent to the user as an explicit ``message`` step.
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import JsonValue

from argus.agents.base import AgentContext, AgentResult, tool_loop
from argus.agents.jsonout import first_json_object, graph_node
from argus.agents.prompts import executor_system, planner_system, replanner_system

MAX_PLAN_STEPS = 6
EXECUTOR_ROUNDS = 6


class PEState(TypedDict):
    request: str
    dialogue: list[str]
    plan: list[str]
    idx: int
    results: list[str]
    message: str | None
    done: bool


def parse_plan(text: str) -> list[str]:
    steps = [m.group(1).strip() for m in re.finditer(r"^\s*\d+[.)]\s*(.+)$", text or "", re.MULTILINE)]
    if not steps and text.strip():
        steps = [text.strip()]
    return steps[:MAX_PLAN_STEPS]


class PlanExecuteAgent:
    architecture = "plan_execute"

    async def run(self, ctx: AgentContext) -> AgentResult:
        tools = await ctx.toolbox.specs()
        tool_list = await ctx.toolbox.describe()
        env = ctx.task.env

        def history(s: PEState) -> str:
            return (
                "\n".join(s["dialogue"])
                + ("\n" if s["dialogue"] else "")
                + "\n".join(
                    f"Step {i + 1} ({s['plan'][i] if i < len(s['plan']) else '?'}): {r}"
                    for i, r in enumerate(s["results"])
                )
            )

        async def planner(s: PEState) -> dict[str, Any]:
            msgs: list[dict[str, JsonValue]] = [
                {"role": "system", "content": planner_system(env, tool_list)},
                {"role": "user", "content": "\n".join(s["dialogue"]) or s["request"]},
            ]
            resp = await ctx.llm(msgs, text_step_kind="plan")
            return {"plan": parse_plan(resp.text or ""), "idx": 0, "results": []}

        async def executor(s: PEState) -> dict[str, Any]:
            step = s["plan"][s["idx"]] if s["idx"] < len(s["plan"]) else "Finish the request."
            msgs: list[dict[str, JsonValue]] = [
                {"role": "system", "content": executor_system(env, s["request"], history(s))},
                {"role": "user", "content": f"Current step: {step}"},
            ]
            summary = await tool_loop(
                ctx, msgs, tools=tools, max_rounds=EXECUTOR_ROUNDS, final_kind="thought"
            )
            return {"results": [*s["results"], summary], "idx": s["idx"] + 1}

        async def replanner(s: PEState) -> dict[str, Any]:
            msgs: list[dict[str, JsonValue]] = [
                {"role": "system", "content": replanner_system(env)},
                {
                    "role": "user",
                    "content": f"Request and conversation:\n{chr(10).join(s['dialogue'])}\n\n"
                    f"Plan:\n"
                    + "\n".join(f"{i + 1}. {p}" for i, p in enumerate(s["plan"]))
                    + f"\n\nResults so far:\n{history(s)}",
                },
            ]
            resp = await ctx.llm(msgs, text_step_kind="thought")
            decision = first_json_object(resp.text) or {}
            action = decision.get("action")
            if action == "replan" and isinstance(decision.get("plan"), list) and decision["plan"]:
                return {
                    "plan": [str(x) for x in decision["plan"]][:MAX_PLAN_STEPS],
                    "idx": 0,
                    "message": None,
                }
            if action == "continue" and s["idx"] < len(s["plan"]):
                return {"message": None}
            message = decision.get("message") if action == "respond" else None
            return {"message": str(message or resp.text or "").strip() or "I couldn't complete the request."}

        async def respond(s: PEState) -> dict[str, Any]:
            msg = s["message"] or ""
            ctx.tracer.step("message", msg)
            reply = await ctx.conversation.send(msg)
            if reply is None:
                return {"done": True}
            return {
                "dialogue": [*s["dialogue"], f"Agent: {msg}", f"User: {reply}"],
                "message": None,
                "done": False,
            }

        def after_replan(s: PEState) -> str:
            return "respond" if s["message"] else "executor"

        def after_respond(s: PEState) -> str:
            return END if s["done"] else "planner"

        g = StateGraph(PEState)
        g.add_node("planner", graph_node(planner))
        g.add_node("executor", graph_node(executor))
        g.add_node("replanner", graph_node(replanner))
        g.add_node("respond", graph_node(respond))
        g.add_edge(START, "planner")
        g.add_edge("planner", "executor")
        g.add_edge("executor", "replanner")
        g.add_conditional_edges("replanner", after_replan, ["respond", "executor"])
        g.add_conditional_edges("respond", after_respond, ["planner", END])
        graph = g.compile()
        opener = ctx.conversation.opener()
        final = await graph.ainvoke(
            {
                "request": opener,
                "dialogue": [f"User: {opener}"],
                "plan": [],
                "idx": 0,
                "results": [],
                "message": None,
                "done": False,
            },
            config={"recursion_limit": 4 * ctx.max_steps + 10},
        )
        return AgentResult(final_message=ctx.conversation.transcript[-1][1] if final["done"] else None)
