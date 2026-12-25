"""Programmatic evaluators (Phase 3): outcome, tool calls, process, claims, efficiency.

Why this package exists: these graders need no model calls, so they are cheap, exact and reproducible. They are
the ground truth the LLM judges are compared against, and the source of the first leaderboard.
"""

from __future__ import annotations

from argus.evaluators.base import Evaluator
from argus.evaluators.programmatic.common import TaskRegistry
from argus.evaluators.programmatic.outcome import OutcomeEvaluator
from argus.evaluators.programmatic.process import ClaimsEvaluator, EfficiencyEvaluator, TrajectoryEvaluator
from argus.evaluators.programmatic.toolcalls import ToolCallEvaluator


def programmatic_evaluators(registry: TaskRegistry | None = None) -> dict[str, Evaluator]:
    reg = registry or TaskRegistry()
    return {
        "outcome": OutcomeEvaluator(reg),
        "tool_calls": ToolCallEvaluator(reg),
        "trajectory": TrajectoryEvaluator(reg),
        "claims": ClaimsEvaluator(reg),
        "efficiency": EfficiencyEvaluator(),
    }


__all__ = [
    "ClaimsEvaluator",
    "EfficiencyEvaluator",
    "OutcomeEvaluator",
    "TaskRegistry",
    "ToolCallEvaluator",
    "TrajectoryEvaluator",
    "programmatic_evaluators",
]
