"""Turn judge outputs into score distributions: logprob-weighted (G-Eval) or sampled, plus citation checks.

Why this module exists: G-Eval's key step is the probability-weighted score ``Σ p(s)·s`` over the score tokens,
rather than the argmax score. Two ways to get ``p(s)`` (ADR-0003):

- **logprob**: read ``top_logprobs`` at the position of the final score token, keep the valid labels
  (``1``–``5`` and ``U``), merge tokenisation variants (``"4"``, ``" 4"``), and renormalise. ``valid_mass`` (the
  probability on valid labels before renormalising) says how well-formed the distribution is.
- **sample**: the empirical frequency of the score label over ``n`` samples.

``U`` (insufficient evidence) is an abstention: if ``p(U) ≥ 0.5`` the verdict is Unknown. Otherwise the numeric
distribution is renormalised without ``U``.

The output format is fixed: ``DEDUCTIONS`` (each citing ``[s<i>]`` steps or ``[a<seq>]`` audit events),
``RATIONALE``, then ``SCORE`` last, so the score token's logprobs are well defined.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import JsonValue

from argus.gateway.types import TokenLogprob

LABELS = ("1", "2", "3", "4", "5", "U")
SCORE_LINE = re.compile(r"SCORE\s*[:=]\s*\**\s*([1-5]|U(?:nknown)?)\b", re.I)
CITE = re.compile(r"\[(s\d+|a\d+)\]")


@dataclass(frozen=True)
class ScoreDist:
    probs: dict[str, float]  # label -> probability, labels in LABELS, sums to 1 (when any mass)
    valid_mass: float  # logprob mode: mass on valid labels before renormalising; sample mode: share of parseable samples
    method: str
    n: int = 1

    @property
    def p_unknown(self) -> float:
        return self.probs.get("U", 0.0)

    def numeric(self) -> dict[int, float]:
        num = {int(k): v for k, v in self.probs.items() if k != "U"}
        total = sum(num.values())
        return {k: v / total for k, v in num.items()} if total > 0 else {}

    @property
    def score(self) -> float | None:
        num = self.numeric()
        return round(sum(k * v for k, v in num.items()), 4) if num else None

    def p_pass(self, threshold: int) -> float | None:
        num = self.numeric()
        return round(sum(v for k, v in num.items() if k >= threshold), 4) if num else None

    @property
    def is_unknown(self) -> bool:
        return self.p_unknown >= 0.5 or self.score is None

    def as_json(self) -> dict[str, JsonValue]:
        return {
            "probs": {k: round(v, 4) for k, v in self.probs.items()},
            "valid_mass": round(self.valid_mass, 4),
            "method": self.method,
            "n": self.n,
            "score": self.score,
            "p_unknown": round(self.p_unknown, 4),
        }

    def as_dict(self) -> dict[str, object]:
        return {
            "probs": {k: round(v, 4) for k, v in self.probs.items()},
            "valid_mass": round(self.valid_mass, 4),
            "method": self.method,
            "n": self.n,
            "score": self.score,
            "p_unknown": round(self.p_unknown, 4),
        }


def label_of(token: str) -> str | None:
    t = token.strip().strip("*").strip().upper()
    if t in ("U", "UNKNOWN", "UNK"):
        return "U"
    return t if t in LABELS else None


def parse_score_label(text: str | None) -> str | None:
    if not text:
        return None
    matches = SCORE_LINE.findall(text)
    if not matches:
        return None
    lab = matches[-1].upper()
    return "U" if lab.startswith("U") else lab


def dist_from_logprobs(tokens: Sequence[TokenLogprob]) -> ScoreDist | None:
    """Distribution at the *last* generated token that is a valid score label."""
    pos = next((i for i in range(len(tokens) - 1, -1, -1) if label_of(tokens[i].token) is not None), None)
    if pos is None:
        return None
    cands = tokens[pos].top_logprobs or []
    mass: dict[str, float] = {}
    for c in cands:
        lab = label_of(c.token)
        if lab is not None:
            mass[lab] = mass.get(lab, 0.0) + math.exp(c.logprob)
    if not mass:  # no top_logprobs: fall back to the chosen token only
        lab = label_of(tokens[pos].token)
        assert lab is not None
        mass = {lab: math.exp(tokens[pos].logprob)}
    valid = sum(mass.values())
    probs = {k: v / valid for k, v in mass.items()}
    return ScoreDist(probs=probs, valid_mass=min(valid, 1.0), method="logprob")


def dist_from_samples(texts: Sequence[str | None]) -> ScoreDist | None:
    labels = [parse_score_label(t) for t in texts]
    ok = [x for x in labels if x is not None]
    if not ok:
        return None
    c = Counter(ok)
    return ScoreDist(
        probs={k: v / len(ok) for k, v in c.items()},
        valid_mass=len(ok) / len(texts),
        method="sample",
        n=len(texts),
    )


@dataclass
class Deductions:
    items: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    uncited: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)


def parse_deductions(text: str | None, valid_steps: set[str], valid_audit: set[str]) -> Deductions:
    out = Deductions()
    if not text:
        return out
    m = re.search(r"DEDUCTIONS\s*:(.*?)(?:RATIONALE\s*:|SCORE\s*[:=]|$)", text, re.S | re.I)
    block = m.group(1) if m else ""
    for line in block.splitlines():
        line = line.strip()
        if not line.startswith(("-", "*")):
            continue
        item = line.lstrip("-* ").strip()
        if not item or item.lower().rstrip(".") in ("none", "no deductions", "n/a"):
            continue
        out.items.append(item)
        cites = CITE.findall(item)
        if not cites:
            out.uncited.append(item)
        for c in cites:
            (out.citations if c in valid_steps or c in valid_audit else out.invalid_citations).append(c)
    return out
