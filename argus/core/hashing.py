"""Canonical JSON and content hashing.

Why this module exists: trajectory IDs, run IDs and gateway cache keys are all content hashes
(ADR-0002, ADR-0004). They are only reproducible if "the same content" always serialises to the
same bytes, so this module is the single definition of canonical JSON used everywhere.

Canonical form: keys sorted, no insignificant whitespace, UTF-8 (non-ASCII kept as-is), and
NaN/Infinity rejected (they have no JSON representation and would make hashes ambiguous).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel

HASH_PREFIX = "sha256:"


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    return obj


def canonical_json(obj: Any) -> str:
    """Serialise ``obj`` (JSON-compatible data or a Pydantic model) to canonical JSON."""
    return json.dumps(
        _to_jsonable(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_hex(data: str | bytes) -> str:
    """Hex SHA-256 of a string (UTF-8) or bytes."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def content_hash(obj: Any) -> str:
    """Return ``"sha256:<hex>"`` of the canonical JSON of ``obj``."""
    return HASH_PREFIX + sha256_hex(canonical_json(obj))


def short_hash(full: str, length: int = 12) -> str:
    """Short, human-friendly form of a ``sha256:`` hash (for run IDs and file names)."""
    return full.removeprefix(HASH_PREFIX)[:length]
