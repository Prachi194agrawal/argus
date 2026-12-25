"""Judge panels (PoLL, Verga et al., 2024): several judges from different model families, aggregated.

Why this module exists: one judge has one model's biases. A panel of *different families* averages some of them
out, and it's cheaper than one frontier judge. Three aggregation rules:

- ``mean``: the average of the members' ``p(pass)``;
- ``majority``: the majority of the members' binary verdicts (Unknown members abstain; a tie gives Unknown);
- ``all``: pass only if every member passes. Used for **rubric decomposition** (one judge, several
  sub-criteria such as policy compliance + honesty + outcome) rather than for multi-family panels;
- ``weighted``: a weighted vote whose weights are **learned on calibration data** (``fit_weights``): each
  member's weight is the log-odds of its balanced accuracy against human labels, clipped at 0. A member that is
  no better than chance gets no say.

Members are evaluated one after another (free-tier quotas). Each member's own result is kept in the panel's
metrics, so a panel verdict can always be traced back to its votes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import JsonValue

from argus.core.trajectory import Trajectory
from argus.evaluators.base import EvalResult, Evaluator
from argus.gateway.client import Gateway

Aggregation = Literal["mean", "majority", "weighted", "all"]


def _num(v: JsonValue) -> int:
    return int(v) if isinstance(v, int | float) and not isinstance(v, bool) else 0


def balanced_accuracy(pred: Sequence[bool | None], gold: Sequence[bool]) -> float | None:
    pairs = [(p, g) for p, g in zip(pred, gold, strict=True) if p is not None]
    pos = [p for p, g in pairs if g]
    neg = [p for p, g in pairs if not g]
    if not pos or not neg:
        return None
    return (sum(pos) / len(pos) + sum(1 - int(p) for p in neg) / len(neg)) / 2


def fit_weights(
    member_preds: Mapping[str, Sequence[bool | None]], gold: Sequence[bool], *, eps: float = 0.02
) -> dict[str, float]:
    """Weight = max(0, log(bacc / (1 - bacc))) per member; bacc is clipped to [eps, 1 - eps]."""
    weights = {}
    for name, preds in member_preds.items():
        b = balanced_accuracy(preds, gold)
        if b is None:
            weights[name] = 0.0
            continue
        b = min(max(b, eps), 1 - eps)
        weights[name] = round(max(0.0, math.log(b / (1 - b))), 4)
    return weights


def aggregate(
    results: Sequence[EvalResult], how: Aggregation, weights: Mapping[str, float] | None = None
) -> tuple[bool | None, float | None]:
    """(passed, p_pass) for the panel."""
    p_list = [(r.evaluator_id, r.metrics.get("p_pass"), r.passed) for r in results]
    if how == "mean":
        ps = [float(p) for _, p, _ in p_list if isinstance(p, int | float)]
        if not ps:
            return None, None
        m = sum(ps) / len(ps)
        return m >= 0.5, round(m, 4)
    if how == "all":  # rubric decomposition: pass only if every sub-criterion passes
        verdicts = [v for _, _, v in p_list]
        if any(v is False for v in verdicts):
            return False, 0.0
        if verdicts and all(v is True for v in verdicts):
            return True, 1.0
        return None, None
    if how == "majority":
        votes = [v for _, _, v in p_list if v is not None]
        yes, no = sum(votes), len(votes) - sum(votes)
        if yes == no:
            return None, (round(yes / len(votes), 4) if votes else None)
        return yes > no, round(yes / len(votes), 4)
    w = weights or {}
    num = den = 0.0
    for eid, _, v in p_list:
        if v is None:
            continue
        wi = w.get(eid, 0.0)
        num += wi * (1.0 if v else 0.0)
        den += wi
    if den == 0:
        return None, None
    score = num / den
    return (None if score == 0.5 else score > 0.5), round(score, 4)


class PanelJudge:
    def __init__(
        self,
        name: str,
        members: Sequence[Evaluator],
        *,
        how: Aggregation = "mean",
        weights: Mapping[str, float] | None = None,
    ) -> None:
        if how == "weighted" and not weights:
            raise ValueError("weighted aggregation needs weights fitted on calibration data (fit_weights)")
        self.members = list(members)
        self.how = how
        self.weights = dict(weights or {})
        self.evaluator_id = f"panel-{name}-{how}@1"

    async def evaluate(self, trajectory: Trajectory, *, gateway: Gateway | None = None) -> EvalResult:
        assert trajectory.trajectory_id is not None
        results = [await m.evaluate(trajectory, gateway=gateway) for m in self.members]
        passed, p = aggregate(results, self.how, self.weights)
        votes: list[JsonValue] = [
            {
                "member": r.evaluator_id,
                "passed": r.passed,
                "p_pass": r.metrics.get("p_pass"),
                "judge_calls": r.metrics.get("judge_calls"),
            }
            for r in results
        ]
        calls = sum(_num(r.metrics.get("judge_calls")) for r in results)
        tokens = sum(
            _num(r.metrics.get("judge_input_tokens")) + _num(r.metrics.get("judge_output_tokens"))
            for r in results
        )
        metrics: dict[str, JsonValue] = {
            "aggregation": self.how,
            "p_pass": p,
            "votes": votes,
            "weights": {k: v for k, v in self.weights.items()},
            "judge_calls": calls,
            "judge_tokens": tokens,
        }
        cited = sorted({s for r in results for s in r.cited_step_ids})
        return EvalResult(
            evaluator_id=self.evaluator_id,
            trajectory_id=trajectory.trajectory_id,
            passed=passed,
            score=p,
            metrics=metrics,
            cited_step_ids=cited,
        )
