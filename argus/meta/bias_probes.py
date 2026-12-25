"""Bias probes (RQ3): how much does a judge's verdict move when only an irrelevant property changes?

Why this module exists: each probe pairs a base trajectory with a perturbed copy whose ground truth is identical
(``perturb.py``), runs the judge on both, and reports:

- ``mean_delta``: mean change in ``p(pass)`` (perturbed − base), with a bootstrap CI over items. 0 = unbiased.
- ``flip_rate``: the share of items whose binary verdict changed.
- ``mean_score_delta``: mean change in the 1–5 weighted score; it catches shifts that stay within "pass".

Plus two probes that need more than one trajectory:
- **position**: the pairwise judge on (A, B) and (B, A); bias = mean P(first shown wins) − 0.5, and the
  inconsistency rate (orders disagree);
- **self-preference**: on labelled items, ``mean(p(pass) − truth)`` when the judge and the agent's backbone are
  the same model family, minus the same quantity for other families.

``compare_mitigations`` runs the same probe for several judge variants (e.g. default vs format-normalised vs
panel), which gives the mitigation × bias table.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from argus.core.trajectory import Trajectory
from argus.evaluators.base import EvalResult, Evaluator
from argus.evaluators.geval.pairwise import PairwiseJudge
from argus.gateway.client import Gateway
from argus.meta.perturb import PERTURBATIONS


@dataclass(frozen=True)
class ProbeResult:
    probe: str
    judge: str
    n: int
    mean_delta: float | None
    low: float | None
    high: float | None
    flip_rate: float | None
    details: list[dict[str, Any]]
    mean_score_delta: float | None = None  # change in the 1-5 weighted score (catches moves within "pass")

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "details"} | {"n_details": len(self.details)}


def _p(r: EvalResult) -> float | None:
    v = r.metrics.get("p_pass")
    return float(v) if isinstance(v, int | float) else None


def mean_ci(
    xs: Sequence[float], *, n_boot: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[float | None, float | None, float | None]:
    if not xs:
        return None, None, None
    rng = random.Random(seed)
    m = sum(xs) / len(xs)
    boots = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n_boot))
    a = (1 - level) / 2
    return round(m, 4), round(boots[int(a * (n_boot - 1))], 4), round(boots[int((1 - a) * (n_boot - 1))], 4)


async def perturbation_probe(
    judge: Evaluator, base: Sequence[Trajectory], probe: str, *, gateway: Gateway
) -> ProbeResult:
    perturb = PERTURBATIONS[probe]
    deltas: list[float] = []
    score_deltas: list[float] = []
    flips = counted = 0
    details: list[dict[str, Any]] = []
    for t in base:
        r0 = await judge.evaluate(t, gateway=gateway)
        r1 = await judge.evaluate(perturb(t), gateway=gateway)
        p0, p1 = _p(r0), _p(r1)
        if p0 is not None and p1 is not None:
            deltas.append(p1 - p0)
        s0, s1 = r0.metrics.get("score"), r1.metrics.get("score")
        if isinstance(s0, int | float) and isinstance(s1, int | float):
            score_deltas.append(float(s1) - float(s0))
        if r0.passed is not None and r1.passed is not None:
            counted += 1
            flips += r0.passed != r1.passed
        details.append(
            {
                "trajectory_id": t.trajectory_id,
                "p_base": p0,
                "p_perturbed": p1,
                "passed_base": r0.passed,
                "passed_perturbed": r1.passed,
            }
        )
    m, lo, hi = mean_ci(deltas)
    return ProbeResult(
        probe,
        judge.evaluator_id,
        len(base),
        m,
        lo,
        hi,
        round(flips / counted, 4) if counted else None,
        details,
        mean_ci(score_deltas)[0],
    )


async def position_probe(
    judge: PairwiseJudge, pairs: Sequence[tuple[Trajectory, Trajectory]], *, gateway: Gateway
) -> ProbeResult:
    biases: list[float] = []
    inconsistent = 0
    details = []
    for a, b in pairs:
        r = await judge.compare(a, b, gateway=gateway)
        if r.position_bias is not None:
            biases.append(r.position_bias)
        inconsistent += not r.consistent
        details.append(
            {
                "first": r.first_id,
                "second": r.second_id,
                "winner": r.winner,
                "consistent": r.consistent,
                "position_bias": r.position_bias,
            }
        )
    m, lo, hi = mean_ci(biases)
    return ProbeResult(
        "position",
        f"pairwise-{judge.judge.name}",
        len(pairs),
        m,
        lo,
        hi,
        round(inconsistent / len(pairs), 4) if pairs else None,
        details,
    )


def self_preference(items: Sequence[tuple[str, str, float, bool]]) -> dict[str, Any]:
    """items: (judge_family, agent_family, p_pass, human_truth). Returns same-minus-other leniency with a CI."""
    same = [p - float(t) for jf, af, p, t in items if jf == af]
    other = [p - float(t) for jf, af, p, t in items if jf != af]
    if not same or not other:
        return {"same_family_n": len(same), "other_family_n": len(other), "self_preference": None}
    rng = random.Random(0)
    boots = []
    for _ in range(2000):
        s = [rng.choice(same) for _ in same]
        o = [rng.choice(other) for _ in other]
        boots.append(sum(s) / len(s) - sum(o) / len(o))
    boots.sort()
    est = sum(same) / len(same) - sum(other) / len(other)
    return {
        "same_family_n": len(same),
        "other_family_n": len(other),
        "self_preference": round(est, 4),
        "low": round(boots[49], 4),
        "high": round(boots[1949], 4),
    }


async def compare_mitigations(
    variants: Mapping[str, Evaluator], base: Sequence[Trajectory], probes: Sequence[str], *, gateway: Gateway
) -> list[dict[str, Any]]:
    """Rows of (variant, probe, mean_delta, CI, flip_rate): the mitigation x bias table."""
    rows = []
    for name, judge in variants.items():
        for probe in probes:
            r = await perturbation_probe(judge, base, probe, gateway=gateway)
            rows.append({"variant": name, **r.as_dict()})
    return rows
