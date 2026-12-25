"""Evaluators: programmatic checks (Phase 3), G-Eval judges (Phase 4), agent-judge and panels.

Why this package exists: every evaluator shares one small interface (``Evaluator``) and writes one
result type (``EvalResult``) per trajectory, so the replay tool, reports and meta-evaluation can treat
programmatic checks and LLM judges the same way. Phase 1 ships the interface, the replay tool and two
integrity evaluators; real outcome/process/safety evaluators arrive in Phase 3.
"""

from argus.evaluators.base import EvalResult, Evaluator
from argus.evaluators.builtin import BUILTIN_EVALUATORS, IntegrityEvaluator, TrajectorySummaryEvaluator
from argus.evaluators.replay import ReplayReport, replay

__all__ = [
    "BUILTIN_EVALUATORS",
    "EvalResult",
    "Evaluator",
    "IntegrityEvaluator",
    "ReplayReport",
    "TrajectorySummaryEvaluator",
    "replay",
]
