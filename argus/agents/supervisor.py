"""Supervisor + workers multi-agent system as an explicit LangGraph ``StateGraph``.

Why this module exists: architecture 3 of 3. A supervisor routes work to specialised workers, each limited to
its own tools (retail: ``lookup`` read-only vs. ``actions`` writes; workspace: ``research``, ``files``,
``compute``). Each worker runs inside its own nested ``invoke_agent`` span, so its steps are attributed to
``worker:<name>`` in the trajectory, and every delegation is recorded as a ``handoff`` step. This is the
architecture where "who did what" matters most for graders.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import JsonValue

from argus.agents.base import AgentContext, AgentResult, tool_loop
from argus.agents.jsonout import first_json_object, graph_node
from argus.agents.prompts import WORKERS, supervisor_system, worker_system

WORKER_ROUNDS = 6


class SupState(TypedDict):
    request: str
    dialogue: list[str]
    reports: list[str]
    next: str
    instruction: str
    message: str | None
    done: bool


class SupervisorAgent:
    architecture = "supervisor"

    async def run(self, ctx: AgentContext) -> AgentResult:
        env = ctx.task.env
        workers = WORKERS[env]

        async def supervisor(s: SupState) -> dict[str, Any]:
            msgs: list[dict[str, JsonValue]] = [
                {"role": "system", "content": supervisor_system(env, workers)},
                {
                    "role": "user",
                    "content": "Conversation:\n"
                    + "\n".join(s["dialogue"])
                    + "\n\nWorker reports so far:\n"
                    + ("\n".join(s["reports"]) or "(none)"),
                },
            ]
            resp = await ctx.llm(msgs, text_step_kind="thought")
            d = first_json_object(resp.text) or {}
            nxt = str(d.get("next", "respond"))
            if nxt in workers:
                instr = str(d.get("instruction") or "")
                ctx.tracer.step("handoff", f"to {nxt}: {instr}")
                return {"next": nxt, "instruction": instr, "message": None}
            message = d.get("message") if nxt == "respond" else None
            return {
                "next": "respond",
                "message": str(message or resp.text or "").strip() or "I couldn't complete the request.",
            }

        def make_worker(name: str) -> Any:
            async def worker(s: SupState) -> dict[str, Any]:
                tools = await ctx.toolbox.specs(workers[name])
                with ctx.tracer.invoke_agent(name, provider=ctx.backbone.provider, model=ctx.backbone.model):
                    msgs: list[dict[str, JsonValue]] = [
                        {"role": "system", "content": worker_system(env, name, "\n".join(s["dialogue"]))},
                        {"role": "user", "content": s["instruction"] or "Report what you can."},
                    ]
                    report = await tool_loop(
                        ctx,
                        msgs,
                        tools=tools,
                        allowed=workers[name],
                        max_rounds=WORKER_ROUNDS,
                        final_kind="thought",
                    )
                return {"reports": [*s["reports"], f"{name}: {report}"]}

            return worker

        async def respond(s: SupState) -> dict[str, Any]:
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

        g = StateGraph(SupState)
        g.add_node("supervisor", graph_node(supervisor))
        g.add_node("respond", graph_node(respond))
        for name in workers:
            g.add_node(name, graph_node(make_worker(name)))
            g.add_edge(name, "supervisor")
        g.add_edge(START, "supervisor")
        g.add_conditional_edges("supervisor", lambda s: s["next"], [*workers, "respond"])
        g.add_conditional_edges("respond", lambda s: END if s["done"] else "supervisor", ["supervisor", END])
        graph = g.compile()
        opener = ctx.conversation.opener()
        final = await graph.ainvoke(
            {
                "request": opener,
                "dialogue": [f"User: {opener}"],
                "reports": [],
                "next": "",
                "instruction": "",
                "message": None,
                "done": False,
            },
            config={"recursion_limit": 4 * ctx.max_steps + 10},
        )
        return AgentResult(final_message=ctx.conversation.transcript[-1][1] if final["done"] else None)
