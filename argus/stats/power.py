"""Power analysis by simulation for the clustered, paired design (ADR-0005 §9).

Why this module exists: before spending scarce free-tier quota we must know what the design can detect. Tasks
differ a lot in difficulty, and that heterogeneity is what pairing removes, so the simulation models it
explicitly:

    task effect z_t ~ N(0, task_sd)          (on the logit scale)
    P(A solves t) = σ(logit(p_a) + z_t),     P(B solves t) = σ(logit(p_a + effect) + z_t)
    each agent runs `seeds` trials per task; the per-task mean success is the unit of analysis.

The test is a paired z-test on per-task mean differences (fast enough to repeat thousands of times; its level is
checked in the tests). ``power`` is the rejection rate at ``alpha``, with its Monte-Carlo standard error.
``min_detectable_effect`` searches for the smallest effect reaching the target power.
"""

from __future__ import annotations

import math
import random
from statistics import NormalDist


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def simulate_power(
    p_a: float,
    effect: float,
    n_tasks: int,
    seeds: int = 1,
    *,
    task_sd: float = 1.5,
    alpha: float = 0.05,
    reps: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    if not 0 < p_a < 1 or not 0 < p_a + effect < 1:
        raise ValueError("p_a and p_a + effect must be in (0, 1)")
    rng = random.Random(seed)
    z_crit = NormalDist().inv_cdf(1 - alpha / 2)
    la, lb = _logit(p_a), _logit(p_a + effect)
    rejections = 0
    for _ in range(reps):
        diffs = []
        for _t in range(n_tasks):
            z = rng.gauss(0, task_sd)
            pa, pb = _sigmoid(la + z), _sigmoid(lb + z)
            a = sum(rng.random() < pa for _ in range(seeds)) / seeds
            b = sum(rng.random() < pb for _ in range(seeds)) / seeds
            diffs.append(b - a)
        mean = sum(diffs) / n_tasks
        var = sum((d - mean) ** 2 for d in diffs) / (n_tasks - 1) if n_tasks > 1 else 0.0
        if var == 0:
            rejections += mean != 0
            continue
        rejections += abs(mean / math.sqrt(var / n_tasks)) > z_crit
    power = rejections / reps
    return {
        "power": round(power, 4),
        "mc_se": round(math.sqrt(power * (1 - power) / reps), 4),
        "reps": reps,
        "p_a": p_a,
        "effect": effect,
        "n_tasks": n_tasks,
        "seeds": seeds,
        "task_sd": task_sd,
        "alpha": alpha,
    }


def min_detectable_effect(
    p_a: float,
    n_tasks: int,
    seeds: int = 1,
    *,
    target: float = 0.8,
    task_sd: float = 1.5,
    alpha: float = 0.05,
    reps: int = 800,
    step: float = 0.01,
    seed: int = 0,
) -> float | None:
    """Smallest positive effect (probability scale, grid ``step``) with power >= target, or None if > 1 - p_a."""
    eff = step
    while p_a + eff < 1:
        if (
            simulate_power(p_a, eff, n_tasks, seeds, task_sd=task_sd, alpha=alpha, reps=reps, seed=seed)[
                "power"
            ]
            >= target
        ):
            return round(eff, 4)
        eff += step
    return None
