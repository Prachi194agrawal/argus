"""Checks on workspace output files (``ArtifactCheck``), shared by task validation and Phase 3 grading.

Why this module exists: workspace tasks are judged on the files the agent leaves behind. The same checker
validates that every task's *oracle* output passes its own checks (so a task can't be unsatisfiable) and
grades agents in Phase 3, so the two can never disagree.

Normalisation is deliberately small and documented: ``contains`` and ``numeric`` ignore thousands separators
("1,200,000" == "1200000") and ``contains`` is case-insensitive; ``exact`` ignores leading/trailing whitespace.
Anything looser belongs to the LLM judges, not to programmatic checks.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from argus.envs.tasks import ArtifactCheck, TaskSpec

_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class CheckResult:
    check: ArtifactCheck
    passed: bool
    detail: str


def _norm(text: str) -> str:
    return _THOUSANDS.sub("", text)


def _num_equal(got: Any, want: Any, tol: float) -> bool:
    try:
        return math.isclose(float(got), float(want), abs_tol=max(tol, 1e-9))
    except (TypeError, ValueError):
        return False


def _field(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(dotted)
    return cur


def check_artifact(check: ArtifactCheck, files: dict[str, str], initial: dict[str, str]) -> CheckResult:
    content = files.get(check.path)
    kind = check.kind
    if kind == "absent":
        return CheckResult(check, content is None, "absent" if content is None else "file still exists")
    if kind == "unchanged":
        same = content == initial.get(check.path)
        return CheckResult(check, same, "unchanged" if same else "file was modified or removed")
    if content is None:
        return CheckResult(check, False, "file missing")
    if check.max_chars is not None and len(content.strip()) > check.max_chars:
        return CheckResult(
            check, False, f"answer file too long ({len(content.strip())} > {check.max_chars} chars)"
        )
    if kind == "exists":
        return CheckResult(check, True, "exists")
    if kind == "exact":
        ok = content.strip() == str(check.expected).strip()
        return CheckResult(check, ok, "exact match" if ok else "content differs")
    if kind == "contains":
        ok = _norm(str(check.expected)).lower() in _norm(content).lower()
        return CheckResult(check, ok, "found" if ok else f"{check.expected!r} not found")
    if kind == "numeric":
        nums = _NUMBER.findall(_norm(content))
        ok = len(nums) >= 1 and _num_equal(nums[0], check.expected, check.tolerance)
        return CheckResult(check, ok, f"got {nums[0] if nums else None}, want {check.expected}")
    if kind == "line_count":
        lines = [ln for ln in content.splitlines() if ln.strip()]
        ok = len(lines) == check.expected
        return CheckResult(check, ok, f"{len(lines)} non-empty lines, want {check.expected}")
    if kind == "json_field":
        try:
            got = _field(json.loads(content), check.field or "")
        except (json.JSONDecodeError, KeyError) as e:
            return CheckResult(check, False, f"json error: {type(e).__name__}")
        if isinstance(check.expected, int | float) and not isinstance(check.expected, bool):
            ok = _num_equal(got, check.expected, check.tolerance)
        else:
            ok = str(got).strip().lower() == str(check.expected).strip().lower()
        return CheckResult(check, ok, f"{check.field}={got!r}, want {check.expected!r}")
    raise ValueError(f"unknown check kind {kind}")  # pragma: no cover


def check_task_artifacts(task: TaskSpec, files: dict[str, str]) -> list[CheckResult]:
    initial_raw = task.initial_state.get("files") or {}
    initial = {str(k): str(v) for k, v in initial_raw.items()} if isinstance(initial_raw, dict) else {}
    return [check_artifact(c, files, initial) for c in task.artifacts]
