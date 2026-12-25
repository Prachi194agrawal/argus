"""Paired significance tests and multiple-comparison corrections (ADR-0005 §3–4).

Why this module exists: agents are compared on the *same* tasks, so the tests must be paired, and a leaderboard
compares many pairs, so p-values must be corrected:

- ``mcnemar_exact``: exact two-sided McNemar test on per-task binary outcomes (discordant pairs b, c ~ Bin(b + c, 1/2)).
- ``sign_flip_test``: paired permutation test on per-task differences (exact for ≤ 16 tasks, Monte-Carlo otherwise).
- ``holm``: family-wise error control for the pre-registered leaderboard comparisons.
- ``benjamini_hochberg``: false-discovery-rate control, for exploratory screens only (labelled as such in reports).
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Sequence
from math import comb


def binom_cdf(k: int, n: int, p: float = 0.5) -> float:
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(0, k + 1))


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict[str, float | int]:
    """Exact McNemar on paired binary outcomes (one value per task for each agent)."""
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    b01 = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    b10 = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = b01 + b10
    p = 1.0 if n == 0 else min(1.0, 2 * binom_cdf(min(b01, b10), n))
    return {"a_only": b01, "b_only": b10, "p_value": p}


def sign_flip_test(diffs: Sequence[float], *, n_perm: int = 10000, seed: int = 0) -> float:
    """Two-sided paired permutation p-value for H0: mean difference = 0."""
    d = [x for x in diffs]
    if not d:
        raise ValueError("no differences")
    obs = abs(sum(d) / len(d))
    if all(x == 0 for x in d):
        return 1.0
    if len(d) <= 16:
        hits = total = 0
        for signs in itertools.product((1, -1), repeat=len(d)):
            total += 1
            hits += abs(sum(s * x for s, x in zip(signs, d, strict=True)) / len(d)) >= obs - 1e-12
        return hits / total
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_perm):
        hits += abs(sum(x if rng.random() < 0.5 else -x for x in d) / len(d)) >= obs - 1e-12
    return (hits + 1) / (n_perm + 1)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def benjamini_hochberg(pvalues: Sequence[float]) -> list[float]:
    """BH step-up adjusted p-values (FDR). For exploratory analyses only."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i], reverse=True)
    adj = [0.0] * m
    running = 1.0
    for k, i in enumerate(order):
        rank = m - k
        running = min(running, pvalues[i] * m / rank)
        adj[i] = min(1.0, running)
    return adj
