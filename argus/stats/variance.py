"""Variance decomposition: how much of the spread in scores is task, seed (trial) and judge noise?

Why this module exists: if seed-to-seed noise dominates, more seeds help; if task heterogeneity dominates, more
tasks help; if judge noise is large, a better judge (or a panel) helps. One-way random-effects ANOVA,
method-of-moments (unbalanced-safe ``n0``), per agent:

    σ²_seed = MSW,   σ²_task = max(0, (MSB − MSW) / n0)

Judge noise is measured on trajectories that have several judge verdicts (samples or panel members):
the mean within-trajectory variance of the binary verdicts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence


def one_way_components(groups: Mapping[str, Sequence[float]]) -> dict[str, float | int | None]:
    gs = [list(g) for g in groups.values() if len(g) > 0]
    k = len(gs)
    n = sum(len(g) for g in gs)
    if k < 2 or n <= k:
        return {"task_var": None, "seed_var": None, "n_tasks": k, "n_obs": n, "task_share": None}
    grand = sum(sum(g) for g in gs) / n
    ssb = sum(len(g) * (sum(g) / len(g) - grand) ** 2 for g in gs)
    ssw = sum(sum((x - sum(g) / len(g)) ** 2 for x in g) for g in gs)
    msb, msw = ssb / (k - 1), ssw / (n - k)
    n0 = (n - sum(len(g) ** 2 for g in gs) / n) / (k - 1)
    task_var = max(0.0, (msb - msw) / n0)
    total = task_var + msw
    return {
        "task_var": round(task_var, 6),
        "seed_var": round(msw, 6),
        "n_tasks": k,
        "n_obs": n,
        "task_share": round(task_var / total, 4) if total > 0 else None,
    }


def judge_noise(verdict_sets: Sequence[Sequence[bool]]) -> float | None:
    """Mean within-trajectory variance of repeated binary judge verdicts (samples or panel members)."""
    vs = [v for v in verdict_sets if len(v) >= 2]
    if not vs:
        return None
    out = []
    for v in vs:
        p = sum(v) / len(v)
        out.append(p * (1 - p) * len(v) / (len(v) - 1))  # unbiased Bernoulli variance
    return round(sum(out) / len(out), 6)
