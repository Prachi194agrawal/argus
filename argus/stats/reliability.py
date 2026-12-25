"""Reliability estimators: pass@k and pass^k, with the unbiased formulas written out.

Why this module exists: a single success rate hides how *consistent* an agent is. For a task with ``n`` trials
of which ``c`` succeeded:

- **pass@k** (Chen et al., 2021): the probability that at least one of ``k`` trials drawn without replacement
  succeeds. Unbiased estimator: ``1 - C(n - c, k) / C(n, k)``.
- **pass^k** (τ-bench, Yao et al., 2024): the probability that *all* ``k`` drawn trials succeed. Unbiased
  estimator: ``C(c, k) / C(n, k)``.

Both need ``k <= n``. Averaged over tasks they give the suite-level numbers. pass^k falls as ``k`` grows for an
unreliable agent even if pass@1 is high, which is exactly what deployment cares about.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    _check(n, c, k)
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    _check(n, c, k)
    return comb(c, k) / comb(n, k)


def _check(n: int, c: int, k: int) -> None:
    if not (0 <= c <= n) or not (1 <= k <= n):
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n (got n={n}, c={c}, k={k})")


def suite_pass_k(outcomes: Mapping[str, Sequence[bool]], k: int, *, hat: bool) -> tuple[float | None, int]:
    """Mean pass@k (``hat=False``) or pass^k (``hat=True``) over tasks with at least ``k`` trials.

    Returns (value, number of tasks used). Tasks with fewer than ``k`` trials are excluded, not padded.
    """
    vals = []
    for trials in outcomes.values():
        n, c = len(trials), sum(bool(x) for x in trials)
        if n >= k:
            vals.append(pass_hat_k(n, c, k) if hat else pass_at_k(n, c, k))
    return (sum(vals) / len(vals) if vals else None), len(vals)
