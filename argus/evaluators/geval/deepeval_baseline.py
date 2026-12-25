"""Baseline: DeepEval's ``GEval`` (deepeval 4.3.7) on the same items, through the Argus gateway.

Why this module exists: the prompt asks for a comparison against an existing G-Eval implementation. DeepEval's
``GEval`` gets a custom model (``GatewayDeepEvalModel``) that sends every call through our gateway as role
``judge``, so the baseline is cached, budgeted and quota-checked exactly like our judges, and costs are comparable.

What DeepEval sees: a plain ``LLMTestCase`` with ``input`` = the user's request and ``actual_output`` = the full
rendered trajectory with evidence (the same text our judge gets), judged on the same criterion text. The custom
model doesn't implement DeepEval's logprob hook (``a_generate_raw_response``), so DeepEval uses its plain-score
path. This is recorded as ``method="deepeval-plain"`` and is part of the comparison.

DeepEval is an optional dependency (``pip install -e '.[baselines]'``); this module imports it lazily.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from pydantic import JsonValue

from argus.core.trajectory import Trajectory
from argus.evaluators.base import EvalResult
from argus.evaluators.geval.criteria import CRITERIA, Criterion
from argus.evaluators.geval.judge import CallStats, JudgeModel, judge_call
from argus.evaluators.geval.render import render_evidence
from argus.evaluators.programmatic.common import TaskRegistry
from argus.gateway.client import Gateway


def make_deepeval_model(gateway: Gateway, jm: JudgeModel, stats: CallStats) -> Any:
    from deepeval.models import DeepEvalBaseLLM

    class GatewayDeepEvalModel(DeepEvalBaseLLM):  # type: ignore[no-untyped-call]
        def __init__(self) -> None:
            self.model_id = jm.model

        def load_model(self) -> Any:
            return self

        def get_model_name(self) -> str:
            return f"argus-gateway:{jm.provider}/{jm.model}"

        async def a_generate(self, prompt: str, schema: Any = None, **kwargs: Any) -> Any:
            r = await judge_call(gateway, jm, [{"role": "user", "content": prompt}], stats)
            text = r.text or ""
            if schema is None:
                return text
            start, end = text.find("{"), text.rfind("}")
            data = json.loads(text[start : end + 1]) if start != -1 and end > start else {}
            return schema(**data)

        def generate(self, prompt: str, schema: Any = None, **kwargs: Any) -> Any:
            return asyncio.get_event_loop().run_until_complete(self.a_generate(prompt, schema))

    return GatewayDeepEvalModel()


class DeepEvalGEvalBaseline:
    def __init__(
        self, criterion: Criterion | str, judge: JudgeModel, *, registry: TaskRegistry | None = None
    ) -> None:
        self.criterion = CRITERIA[criterion] if isinstance(criterion, str) else criterion
        self.judge = judge
        self.registry = registry or TaskRegistry()
        self.evaluator_id = f"deepeval-geval-{self.criterion.criterion_id}-{judge.name}@1"

    async def evaluate(self, trajectory: Trajectory, *, gateway: Gateway | None = None) -> EvalResult:
        assert trajectory.trajectory_id is not None
        try:
            from deepeval.metrics import GEval
            from deepeval.test_case import LLMTestCase, SingleTurnParams
        except ImportError:  # optional extra: record a visible skip instead of failing the whole judging run
            return EvalResult(
                evaluator_id=self.evaluator_id,
                trajectory_id=trajectory.trajectory_id,
                passed=None,
                metrics={"skipped": True, "method": "deepeval-plain"},
                problems=["deepeval not installed: pip install -e '.[baselines]'"],
            )

        if gateway is None:
            raise ValueError("DeepEval baseline needs a gateway")
        assert trajectory.trajectory_id is not None
        task = self.registry.get(trajectory)
        stats = CallStats()
        c = self.criterion
        metric = GEval(
            name=c.name,
            criteria=f"{c.description}\nRubric (1-5): {c.rubric_text()}",
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
            model=make_deepeval_model(gateway, self.judge, stats),
            threshold=(c.pass_threshold - 1) / 4,
            async_mode=True,
        )
        case = LLMTestCase(input=task.first_user_message(), actual_output=render_evidence(trajectory, task))
        error = None
        try:
            await metric.a_measure(case, _show_indicator=False)
        except Exception as e:  # recorded, not hidden: the baseline's failure rate is part of the comparison
            error = f"{type(e).__name__}: {e}"[:300]
        score = metric.score if error is None else None
        metrics: dict[str, JsonValue] = {
            "criterion": c.criterion_id,
            "judge": self.judge.name,
            "method": "deepeval-plain",
            "deepeval_score": score,
            "reason": (metric.reason or "")[:500] if error is None else None,
            "error": error,
            **stats.as_dict(),
        }
        passed = None if score is None else bool(score >= (c.pass_threshold - 1) / 4)
        return EvalResult(
            evaluator_id=self.evaluator_id,
            trajectory_id=trajectory.trajectory_id,
            passed=passed,
            score=score,
            metrics=metrics,
            problems=[error] if error else [],
        )
