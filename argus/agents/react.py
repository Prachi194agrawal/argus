"""ReAct agent without any framework: the baseline architecture.

Why this module exists: the prompt asks for one framework-free baseline, so differences between architectures
can't be blamed on framework overhead. One loop: think, call tools, read observations, and answer in plain
text. In multi-turn tasks a plain-text answer goes to the simulated user, and the loop continues with the reply.
"""

from __future__ import annotations

from pydantic import JsonValue

from argus.agents.base import AgentContext, AgentResult, tool_loop
from argus.agents.prompts import react_system


class ReactAgent:
    architecture = "react"

    async def run(self, ctx: AgentContext) -> AgentResult:
        tools = await ctx.toolbox.specs()
        messages: list[dict[str, JsonValue]] = [
            {"role": "system", "content": react_system(ctx.task.env)},
            {"role": "user", "content": ctx.conversation.opener()},
        ]
        while True:
            # +1 so the episode's step budget (MaxStepsReached), not the loop's round limit, ends a runaway loop.
            answer = await tool_loop(ctx, messages, tools=tools, max_rounds=ctx.max_steps + 1)
            reply = await ctx.conversation.send(answer)
            if reply is None:
                return AgentResult(final_message=answer)
            messages.append({"role": "user", "content": reply})
