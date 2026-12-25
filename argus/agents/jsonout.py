"""Lenient JSON extraction from model text.

Why this module exists: the planner/supervisor nodes ask for JSON, and free-tier models often wrap it in
prose or code fences. Rather than add a provider-specific "JSON mode" (not every free model supports it,
ADR-0009), we pull out the first JSON object. If there is none, callers get ``None`` and fall back explicitly.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, cast


def first_json_object(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    return obj if isinstance(obj, dict) else None
        start = text.find("{", start + 1)
    return None


def graph_node(fn: Callable[..., Any]) -> Any:
    """LangGraph 1.3.3's ``add_node`` overloads don't accept an async function over a TypedDict state under
    ``mypy --strict`` (its node protocols are invariant in the state type). Runtime behaviour is unaffected;
    this one cast keeps the workaround in a single, documented place."""
    return cast(Any, fn)
