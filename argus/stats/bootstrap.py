"""Cluster bootstrap confidence intervals (trials are clustered by task).

Why this module exists (ADR-0005): trials of the same task are correlated (same difficulty, same pitfalls), so
treating 200 trajectories from 120 tasks as 200 independent samples makes intervals too narrow. The cluster
bootstrap resamples **tasks** with replacement and keeps all trials of each resampled task together. The
estimate is the mean over tasks of the per-task mean, so every task carries equal weight whatever its number of
trials. Percentile intervals with a fixed seed make every CI reproducible.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class CI:
    estimate: float
    low: float
    high: float
    n_clusters: int
    n_boot: int
    level: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "estimate": self.estimate,
            "low": self.low,
            "high": self.high,
            "n_clusters": self.n_clusters,
            "n_boot": self.n_boot,
            "level": self.level,
        }


def cluster_means(values: Mapping[str, Sequence[float]]) -> list[float]:
    return [sum(v) / len(v) for v in values.values() if len(v) > 0]


def percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("empty")
    pos = q * (len(sorted_vals) - 1)
    lo, hi = int(pos), min(int(pos) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def cluster_bootstrap_ci(
    values: Mapping[str, Sequence[float]], *, n_boot: int = 2000, level: float = 0.95, seed: int = 0
) -> CI:
    """CI for the mean of per-cluster means. ``values``: cluster id -> trial values."""
    means = cluster_means(values)
    if not means:
        raise ValueError("no clusters with data")
    est = sum(means) / len(means)
    rng = random.Random(seed)
    k = len(means)
    boots = sorted(sum(means[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_boot))
    alpha = (1 - level) / 2
    return CI(
        round(est, 6),
        round(percentile(boots, alpha), 6),
        round(percentile(boots, 1 - alpha), 6),
        k,
        n_boot,
        level,
    )


def paired_cluster_bootstrap_diff(
    a: Mapping[str, Sequence[float]],
    b: Mapping[str, Sequence[float]],
    *,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[CI, float]:
    """CI for mean(a) - mean(b) over tasks present in both, resampling tasks jointly (paired design).

    Also returns a two-sided bootstrap p-value: twice the smaller tail mass of the bootstrap distribution
    around 0 (with a floor of 1/n_boot).
    """
    common = sorted(set(a) & set(b))
    diffs = [sum(a[t]) / len(a[t]) - sum(b[t]) / len(b[t]) for t in common if a[t] and b[t]]
    if not diffs:
        raise ValueError("no common clusters")
    est = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    k = len(diffs)
    boots = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n_boot))
    alpha = (1 - level) / 2
    below = sum(1 for x in boots if x <= 0) / n_boot
    above = sum(1 for x in boots if x >= 0) / n_boot
    p = min(1.0, max(2 * min(below, above), 1 / n_boot))
    ci = CI(
        round(est, 6),
        round(percentile(boots, alpha), 6),
        round(percentile(boots, 1 - alpha), 6),
        k,
        n_boot,
        level,
    )
    return ci, p
