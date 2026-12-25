"""Bias-corrected success rates from an imperfect judge (Lee et al., arXiv 2511.21140) and PPI++ (RQ4).

Why this module exists: a judge's raw pass rate ``p̂`` is biased by its errors. Given the judge's sensitivity
``q1`` and specificity ``q0`` measured on a human-labelled calibration set (``m1`` true passes, ``m0`` true
fails), the Rogan–Gladen estimator ``θ̂ = (p̂ + q0 − 1)/(q0 + q1 − 1)`` corrects it, and Lee et al. give a CI
that includes the calibration uncertainty.

``point_estimator``, ``confidence_interval`` and ``allocate_calibration_sample`` are **faithful ports** of the
authors' reference code (``UW-Madison-Lee-Lab/LLM-judge-reporting``: ``calibration.py``, ``allocation.py``; read
2026-12-15), including the adjusted-Wald smoothing (``p̃ = (n p̂ + z²/2)/(n + z²)``, ``q̃ = (m q̂ + 1)/(m + 2)``)
and the centre shift ``dth``. One deliberate addition: we **refuse** ``q0 + q1 ≤ 1`` (a judge no better than
chance), where the reference code would divide by zero or return a reversed interval.

``ppi_mean`` is prediction-powered inference for a mean (Angelopoulos et al.; PPI++ power tuning, arXiv
2311.01453): it uses the judge on all items and the human labels to correct its bias, with a CI.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist


class JudgeTooWeak(ValueError):
    """q0 + q1 <= 1: the judge is no better than chance; correction is undefined."""


def clip(x: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, x))


def _check(p: float, q0: float, q1: float) -> None:
    for name, v in (("p", p), ("q0", q0), ("q1", q1)):
        if not 0 <= v <= 1:
            raise ValueError(f"{name} must be in [0, 1] (got {v})")
    if q0 + q1 <= 1:
        raise JudgeTooWeak(f"q0 + q1 = {q0 + q1:.3f} <= 1: the judge is no better than chance")


def point_estimator(p: float, q0: float, q1: float) -> float:
    _check(p, q0, q1)
    return clip((p + q0 - 1) / (q0 + q1 - 1))


def confidence_interval(
    p: float, q0: float, q1: float, n: int, m0: int, m1: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Lee et al. CI (port of the reference ``confidence_interval``)."""
    _check(p, q0, q1)
    if min(n, m0, m1) <= 0:
        raise ValueError("n, m0 and m1 must be positive")
    z = NormalDist().inv_cdf(1 - alpha / 2)
    p, q0, q1 = (n * p + z**2 / 2) / (n + z**2), (m0 * q0 + 1) / (m0 + 2), (m1 * q1 + 1) / (m1 + 2)
    nn, mm0, mm1 = n + z**2, m0 + 2, m1 + 2
    th = (p + q0 - 1) / (q0 + q1 - 1)
    dth = 2 * z**2 * (-(1 - th) * q0 * (1 - q0) / mm0 + th * q1 * (1 - q1) / mm1)
    se = math.sqrt(p * (1 - p) / nn + (1 - th) ** 2 * q0 * (1 - q0) / mm0 + th**2 * q1 * (1 - q1) / mm1) / (
        q0 + q1 - 1
    )
    return clip(th + dth - z * se), clip(th + dth + z * se)


def allocate_calibration_sample(
    m: int, p: float, q0_pilot: float = 0.9, q1_pilot: float = 0.9, m_pilot: int = 0, eps: float = 1e-6
) -> tuple[int, int]:
    """(m0, m1): how many true-fail vs true-pass calibration labels to collect (port of the reference code)."""
    if p < eps:
        m1 = m - m_pilot
    else:
        if m_pilot == 0:
            q1_pilot = min(q1_pilot, 1 - eps)
            kappa = (1 - q0_pilot) / (1 - q1_pilot)
        else:
            kappa = (m_pilot * (1 - q0_pilot) + 1) / (m_pilot * (1 - q1_pilot) + 1)
        m1f = m / (1 + (1 / p - 1) * math.sqrt(kappa))
        m1 = max(m_pilot, round(min(m - m_pilot, m1f)))
    return m - m1, m1


@dataclass(frozen=True)
class Corrected:
    raw: float
    corrected: float | None
    low: float | None
    high: float | None
    q0: float
    q1: float
    j: float
    n: int
    m0: int
    m1: int
    flagged: str | None

    def as_dict(self) -> dict[str, object]:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def correct_rate(
    judge_test: Sequence[bool],
    judge_cal: Sequence[bool | None],
    human_cal: Sequence[bool],
    *,
    alpha: float = 0.05,
    min_j: float = 0.5,
) -> Corrected:
    """Raw + corrected rate with CI. Abstentions in the calibration set are dropped (and must be reported)."""
    pairs = [(j, h) for j, h in zip(judge_cal, human_cal, strict=True) if j is not None]
    m1 = sum(1 for _, h in pairs if h)
    m0 = len(pairs) - m1
    if m0 == 0 or m1 == 0 or not judge_test:
        raise ValueError("need positives and negatives in the calibration set, and a non-empty test set")
    q1 = sum(1 for j, h in pairs if h and j) / m1
    q0 = sum(1 for j, h in pairs if not h and not j) / m0
    p = sum(judge_test) / len(judge_test)
    jj = q0 + q1 - 1
    flagged = None if jj >= min_j else f"Youden's J = {jj:.2f} below {min_j}: corrected estimate unreliable"
    try:
        th = point_estimator(p, q0, q1)
        lo, hi = confidence_interval(p, q0, q1, len(judge_test), m0, m1, alpha)
    except JudgeTooWeak as e:
        return Corrected(p, None, None, None, q0, q1, jj, len(judge_test), m0, m1, str(e))
    return Corrected(p, th, lo, hi, q0, q1, jj, len(judge_test), m0, m1, flagged)


def ppi_mean(
    judge_unlabeled: Sequence[float],
    judge_labeled: Sequence[float],
    human_labeled: Sequence[float],
    *,
    alpha: float = 0.05,
    tune: bool = True,
) -> tuple[float, float, float, float]:
    """PPI++ estimate of E[Y]: (estimate, low, high, lambda).

    θ̂ = λ·mean(f(X_u)) + mean(Y − λ·f(X_l)). λ = 1 is classic PPI; ``tune=True`` picks the variance-minimising
    λ (clipped to [0, 1]) as in PPI++.
    """
    n, N = len(human_labeled), len(judge_unlabeled)
    if n < 2 or N < 2 or len(judge_labeled) != n:
        raise ValueError("need >= 2 labelled and >= 2 unlabelled items")
    fu, fl, y = list(judge_unlabeled), list(judge_labeled), list(human_labeled)

    def mean(v: Sequence[float]) -> float:
        return sum(v) / len(v)

    def var(v: Sequence[float]) -> float:
        m = mean(v)
        return sum((x - m) ** 2 for x in v) / (len(v) - 1)

    lam = 1.0
    if tune:
        mfl, my = mean(fl), mean(y)
        cov = sum((a - mfl) * (b - my) for a, b in zip(fl, y, strict=True)) / (n - 1)
        vf = var(fl + fu)
        lam = 0.0 if vf == 0 else clip(cov / ((1 + n / N) * vf))
    est = lam * mean(fu) + mean([yy - lam * f for yy, f in zip(y, fl, strict=True)])
    se = math.sqrt(lam**2 * var(fu) / N + var([yy - lam * f for yy, f in zip(y, fl, strict=True)]) / n)
    z = NormalDist().inv_cdf(1 - alpha / 2)
    return est, est - z * se, est + z * se, lam


def simulate_coverage(
    theta: float,
    q0: float,
    q1: float,
    n: int,
    m0: int,
    m1: int,
    *,
    reps: int = 2000,
    seed: int = 0,
    cal_q0: float | None = None,
    cal_q1: float | None = None,
) -> dict[str, float]:
    """Monte-Carlo check of the corrected estimator: bias, CI coverage, mean CI width.

    ``cal_q0``/``cal_q1`` simulate **calibration drift** (Fiedler, arXiv 2605.06939): the judge's error rates on the
    calibration set differ from those on the test set (e.g. a different agent is being judged). Coverage then
    drops below nominal, which is the failure mode the report must warn about.
    """
    rng = random.Random(seed)
    cq0, cq1 = cal_q0 if cal_q0 is not None else q0, cal_q1 if cal_q1 is not None else q1
    hits = widths = bias = done = 0.0
    for _ in range(reps):
        truth = [rng.random() < theta for _ in range(n)]
        judge = [(rng.random() < q1) if t else (rng.random() >= q0) for t in truth]
        cal_pos = [rng.random() < cq1 for _ in range(m1)]
        cal_neg = [rng.random() < cq0 for _ in range(m0)]
        hq1, hq0 = sum(cal_pos) / m1, sum(cal_neg) / m0
        p = sum(judge) / n
        if hq0 + hq1 <= 1:
            continue
        lo, hi = confidence_interval(p, hq0, hq1, n, m0, m1)
        hits += lo <= theta <= hi
        widths += hi - lo
        bias += point_estimator(p, hq0, hq1) - theta
        done += 1
    if not done:
        return {"coverage": float("nan"), "mean_width": float("nan"), "bias": float("nan"), "valid_reps": 0.0}
    return {"coverage": hits / done, "mean_width": widths / done, "bias": bias / done, "valid_reps": done}
