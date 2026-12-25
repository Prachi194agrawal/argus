"""Built-in Phase 1 evaluators: evidence integrity and a basic trajectory summary.

Why this module exists: replay needs real evaluators to prove it works, and integrity is the one
check every later evaluator depends on. If the audit-log hash chain is broken or tool observations
don't line up with the audit log, nothing downstream can be trusted (design §8, T2). Outcome,
process and safety evaluators arrive in Phase 3.
"""

from __future__ import annotations

from argus.core.trajectory import Trajectory, verify_audit_chain
from argus.evaluators.base import EvalResult, Evaluator
from argus.gateway.client import Gateway


class IntegrityEvaluator:
    """Checks channel 2 (hash chain) and that agent tool calls appear in the audit log."""

    evaluator_id = "integrity@1"

    async def evaluate(self, trajectory: Trajectory, *, gateway: Gateway | None = None) -> EvalResult:
        assert trajectory.trajectory_id is not None
        problems = [f"audit_log: {p}" for p in verify_audit_chain(trajectory.audit_log)]
        audited = {e.call_id for e in trajectory.audit_log if e.call_id is not None}
        unaudited = [
            s.step_id
            for s in trajectory.steps
            if s.tool_call is not None and s.tool_call.call_id not in audited
        ]
        problems.extend(f"{sid}: tool call has no audit-log event" for sid in unaudited)
        if trajectory.compute_id() != trajectory.trajectory_id:
            problems.append("trajectory_id does not match content")
        return EvalResult(
            evaluator_id=self.evaluator_id,
            trajectory_id=trajectory.trajectory_id,
            passed=not problems,
            metrics={"audit_events": len(trajectory.audit_log), "unaudited_tool_calls": len(unaudited)},
            problems=problems,
            cited_step_ids=unaudited,
        )


class TrajectorySummaryEvaluator:
    """Descriptive counts; not a pass/fail evaluator."""

    evaluator_id = "trajectory_summary@1"

    async def evaluate(self, trajectory: Trajectory, *, gateway: Gateway | None = None) -> EvalResult:
        assert trajectory.trajectory_id is not None
        steps = trajectory.steps
        obs = [s.observation for s in steps if s.observation is not None]
        return EvalResult(
            evaluator_id=self.evaluator_id,
            trajectory_id=trajectory.trajectory_id,
            metrics={
                "n_steps": len(steps),
                "n_tool_calls": sum(1 for s in steps if s.kind == "tool_call"),
                "n_tool_errors": sum(1 for o in obs if o.is_error),
                "n_llm_calls": trajectory.usage.n_llm_calls,
                "input_tokens": trajectory.usage.input_tokens,
                "output_tokens": trajectory.usage.output_tokens,
                "cost_usd": trajectory.usage.cost_usd,
                "status": trajectory.status,
            },
        )


BUILTIN_EVALUATORS: dict[str, Evaluator] = {
    e.evaluator_id.split("@")[0]: e for e in (IntegrityEvaluator(), TrajectorySummaryEvaluator())
}
