"""Agreement between a judge and human labels (RQ2): κ, α, rank correlations, confusion, sensitivity, specificity, J.

Why this module exists: "how good is this judge?" has several answers that disagree in instructive ways. Raw
agreement rewards judges that always say "pass" when most items pass; Cohen's κ corrects for chance; Youden's
J = sensitivity + specificity − 1 is what the bias-corrected estimator depends on (ADR-0005: J ≥ 0.5 policy).
Everything is implemented here in plain Python (with tests against hand-computed values), so the numbers don't
depend on library defaults such as tie handling.

Unknown judge verdicts (``None``) are *abstentions*: they are excluded from agreement and reported as coverage.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Binary:
    tp: int
    fp: int
    tn: int
    fn: int
    abstained: int

    @property
    def n(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def sensitivity(self) -> float | None:  # q1 = P(judge pass | truly pass)
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else None

    @property
    def specificity(self) -> float | None:  # q0 = P(judge fail | truly fail)
        return self.tn / (self.tn + self.fp) if self.tn + self.fp else None

    @property
    def youden_j(self) -> float | None:
        s, p = self.sensitivity, self.specificity
        return None if s is None or p is None else s + p - 1

    @property
    def accuracy(self) -> float | None:
        return (self.tp + self.tn) / self.n if self.n else None

    @property
    def coverage(self) -> float:
        total = self.n + self.abstained
        return self.n / total if total else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "abstained": self.abstained,
            "sensitivity": _r(self.sensitivity),
            "specificity": _r(self.specificity),
            "youden_j": _r(self.youden_j),
            "accuracy": _r(self.accuracy),
            "coverage": _r(self.coverage),
        }


def _r(x: float | None) -> float | None:
    return None if x is None else round(x, 4)


def confusion(pred: Sequence[bool | None], gold: Sequence[bool]) -> Binary:
    tp = fp = tn = fn = ab = 0
    for p, g in zip(pred, gold, strict=True):
        if p is None:
            ab += 1
        elif p and g:
            tp += 1
        elif p and not g:
            fp += 1
        elif not p and not g:
            tn += 1
        else:
            fn += 1
    return Binary(tp, fp, tn, fn, ab)


def cohen_kappa(
    a: Sequence[Any], b: Sequence[Any], *, weights: str | None = None, categories: Sequence[Any] | None = None
) -> float | None:
    """Cohen's κ (unweighted, or ``weights="quadratic"`` / ``"linear"`` for ordinal labels). Pairs with None are dropped."""
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
    if not pairs:
        return None
    cats = list(categories) if categories is not None else sorted({x for p in pairs for x in p})
    k = len(cats)
    if k < 2:
        return None
    idx = {c: i for i, c in enumerate(cats)}
    n = len(pairs)
    obs = [[0.0] * k for _ in range(k)]
    for x, y in pairs:
        obs[idx[x]][idx[y]] += 1 / n
    ra = [sum(row) for row in obs]
    rb = [sum(obs[i][j] for i in range(k)) for j in range(k)]

    def w(i: int, j: int) -> float:
        if weights is None:
            return 0.0 if i == j else 1.0
        d = abs(i - j) / (k - 1)
        return d * d if weights == "quadratic" else d

    po = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k))
    pe = sum(w(i, j) * ra[i] * rb[j] for i in range(k) for j in range(k))
    return None if pe == 0 else 1 - po / pe


def krippendorff_alpha(units: Sequence[Sequence[Any]], *, level: str = "nominal") -> float | None:
    """Krippendorff's α for coders x units data. ``units[i]`` = the values given to unit i (None = missing).

    ``level``: "nominal" (δ = 0/1) or "interval" (δ = (a − b)²).
    """
    vals = [[v for v in u if v is not None] for u in units]
    vals = [v for v in vals if len(v) >= 2]
    if not vals:
        return None

    def delta(x: Any, y: Any) -> float:
        return float(x != y) if level == "nominal" else (float(x) - float(y)) ** 2

    n = sum(len(v) for v in vals)
    do = (
        sum(
            sum(delta(x, y) for i, x in enumerate(v) for j, y in enumerate(v) if i != j) / (len(v) - 1)
            for v in vals
        )
        / n
    )
    pooled = [x for v in vals for x in v]
    de = sum(delta(x, y) for i, x in enumerate(pooled) for j, y in enumerate(pooled) if i != j) / (
        n * (n - 1)
    )
    return None if de == 0 else 1 - do / de


def _ranks(xs: Sequence[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    n = len(x)
    if n < 2:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return None if sxx == 0 or syy == 0 else sxy / math.sqrt(sxx * syy)


def spearman(x: Sequence[float | None], y: Sequence[float | None]) -> float | None:
    pairs = [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None]
    if len(pairs) < 2:
        return None
    return pearson(_ranks([p[0] for p in pairs]), _ranks([p[1] for p in pairs]))


def kendall_tau_b(x: Sequence[float | None], y: Sequence[float | None]) -> float | None:
    pairs = [(a, b) for a, b in zip(x, y, strict=True) if a is not None and b is not None]
    n = len(pairs)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = pairs[i][0] - pairs[j][0]
            dy = pairs[i][1] - pairs[j][1]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0) == (dy > 0):
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return None if denom == 0 else (conc - disc) / denom


def bootstrap_j(
    pred: Sequence[bool | None],
    gold: Sequence[bool],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float | None, float | None, float | None]:
    """(J, low, high) with a percentile bootstrap over items."""
    j = confusion(pred, gold).youden_j
    if j is None:
        return None, None, None
    rng = random.Random(seed)
    idx = list(range(len(gold)))
    boots = []
    for _ in range(n_boot):
        s = [rng.choice(idx) for _ in idx]
        bj = confusion([pred[i] for i in s], [gold[i] for i in s]).youden_j
        if bj is not None:
            boots.append(bj)
    boots.sort()
    if not boots:
        return j, None, None
    a = (1 - level) / 2
    return j, boots[int(a * (len(boots) - 1))], boots[int((1 - a) * (len(boots) - 1))]
