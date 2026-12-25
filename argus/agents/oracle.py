"""Oracle "agent": replays a task's oracle tool calls with no LLM. Produces the reference trajectories.

Why this module exists: the prompt asks for reference trajectories per task, and Phase 3 measures step
efficiency against them. Running the oracle through the *same* episode runner, MCP toolbox and tracing as
real agents means a reference trajectory has exactly the same shape as an agent's, with all three evidence
channels, so graders can compare like with like.
"""

from __future__ import annotations

from argus.agents.base import AgentContext, AgentResult


class OracleAgent:
    architecture = "oracle"

    async def run(self, ctx: AgentContext) -> AgentResult:
        for i, call in enumerate(ctx.task.oracle):
            await ctx.toolbox.call(call.tool, dict(call.args), f"oracle_{i}")
        msg = ctx.task.oracle_final_message
        ctx.tracer.step("message", msg)
        return AgentResult(final_message=msg)
