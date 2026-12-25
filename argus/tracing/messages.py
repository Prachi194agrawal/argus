"""Convert OpenAI-style chat messages to the GenAI semconv message JSON format.

Why this module exists: the gateway works with OpenAI-format messages (what LiteLLM accepts), but
``gen_ai.input.messages`` / ``gen_ai.output.messages`` use the semconv format
(``{"role", "parts": [{"type": "text", "content"}, {"type": "tool_call", ...}]}``). The adapter
later reads the semconv form back into Argus steps, so both directions live here.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from argus.tracing import semconv as sc


def _parse_args(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def tool_call_part(tc: dict[str, Any]) -> dict[str, Any]:
    """OpenAI ``tool_calls[i]`` (or Ollama's) -> semconv ``tool_call`` part."""
    fn = tc.get("function") or {}
    return {
        "type": sc.PART_TOOL_CALL,
        "id": tc.get("id") or fn.get("id") or "",
        "name": fn.get("name") or tc.get("name") or "",
        "arguments": _parse_args(fn.get("arguments", tc.get("arguments", {}))),
    }


def to_semconv_input(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role", "user")
        parts: list[dict[str, Any]] = []
        content = m.get("content")
        if role == "tool":
            parts.append(
                {"type": sc.PART_TOOL_CALL_RESPONSE, "id": m.get("tool_call_id", ""), "response": content}
            )
        elif isinstance(content, str) and content:
            parts.append({"type": sc.PART_TEXT, "content": content})
        elif isinstance(content, list):
            for c in content:
                if isinstance(c, dict) and c.get("type") == "text":
                    parts.append({"type": sc.PART_TEXT, "content": c.get("text", "")})
        for tc in m.get("tool_calls") or []:
            parts.append(tool_call_part(tc))
        out.append({"role": role, "parts": parts})
    return out


def to_semconv_output(
    text: str | None, tool_calls: Sequence[dict[str, Any]], finish_reason: str | None
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    if text:
        parts.append({"type": sc.PART_TEXT, "content": text})
    parts.extend(tool_call_part(dict(tc)) for tc in tool_calls)
    msg: dict[str, Any] = {"role": "assistant", "parts": parts}
    if finish_reason is not None:
        msg["finish_reason"] = finish_reason
    return msg
