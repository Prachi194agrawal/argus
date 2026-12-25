"""Fault injection for tools, chaos-engineering style (RQ5, Phase 7).

Why this module exists: real tools time out, return 5xx errors, rate-limit, send truncated JSON, or serve stale
data. Reliability under such faults (pass^k drop, recovery behaviour) is part of what Argus measures. A
``FaultPlan`` in the run config says how often and which kinds. The ``FaultInjector`` decides per tool call,
deterministically from (plan seed, task, trial seed, call number), so a faulted run is reproducible.

Kinds:
- ``timeout``, ``server_error``, ``rate_limit``: the call fails *before* the tool runs (audited as ``error``,
  state unchanged) with a realistic message telling the agent it may retry.
- ``malformed``: the tool *does* run (and is audited with its real result), but the agent receives truncated JSON.
  The agent must re-check rather than assume.
- ``stale``: read tools answer from the episode's initial state (as from an out-of-date replica); write tools are
  never stale.
"""

from __future__ import annotations

import json
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FaultKind = Literal["timeout", "server_error", "rate_limit", "malformed", "stale"]
ALL_KINDS: tuple[FaultKind, ...] = ("timeout", "server_error", "rate_limit", "malformed", "stale")
MESSAGES = {
    "timeout": "timeout: the service did not respond within 10s; the request was not applied. You may retry.",
    "server_error": "503 Service Unavailable: upstream error; the request was not applied. You may retry.",
    "rate_limit": "429 Too Many Requests: rate limit reached; the request was not applied. Retry shortly.",
}


class FaultPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rate: float = Field(ge=0, le=1)
    kinds: list[FaultKind] = Field(default_factory=lambda: list(ALL_KINDS))
    seed: int = 0
    max_per_episode: int = Field(default=3, ge=0)


class FaultInjector:
    def __init__(self, plan: FaultPlan, episode_key: str) -> None:
        self.plan = plan
        self.rng = random.Random(f"{plan.seed}|{episode_key}")
        self.injected: list[tuple[int, str, str]] = []  # (call number, tool, kind)
        self.calls = 0

    def decide(self, tool: str, writes: bool) -> FaultKind | None:
        self.calls += 1
        roll, pick = (
            self.rng.random(),
            self.rng.random(),
        )  # always draw both: decisions don't shift with outcomes
        if len(self.injected) >= self.plan.max_per_episode or roll >= self.plan.rate or not self.plan.kinds:
            return None
        kinds = [k for k in self.plan.kinds if not (k == "stale" and writes)]
        if not kinds:
            return None
        kind = kinds[int(pick * len(kinds)) % len(kinds)]
        self.injected.append((self.calls, tool, kind))
        return kind


def malformed(result: object) -> str:
    """Truncate the JSON form of a result mid-way (what a broken proxy might deliver)."""
    text = json.dumps(result, sort_keys=True, default=str)
    return text[: max(1, len(text) // 2)]
