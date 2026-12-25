"""Canonical JSON must be order-independent, Unicode-preserving and reject NaN."""

from __future__ import annotations

import math

import pytest

from argus.core.config import ModelRef
from argus.core.hashing import canonical_json, content_hash, sha256_hex, short_hash


def test_key_order_does_not_matter() -> None:
    assert canonical_json({"b": 1, "a": [1, {"y": 2, "x": 1}]}) == canonical_json(
        {"a": [1, {"x": 1, "y": 2}], "b": 1}
    )


def test_compact_and_unicode_kept() -> None:
    assert canonical_json({"k": "é 🙂"}) == '{"k":"é 🙂"}'


def test_nan_rejected() -> None:
    with pytest.raises(ValueError):
        canonical_json({"x": math.nan})


def test_content_hash_format_and_model_equivalence() -> None:
    m = ModelRef(provider="groq", model="x", role="judge")
    h = content_hash(m)
    assert h.startswith("sha256:") and len(h) == 7 + 64
    assert h == content_hash(m.model_dump(mode="json"))
    assert short_hash(h) == h[7:19]


def test_sha256_hex_bytes_and_str_agree() -> None:
    assert sha256_hex("abc") == sha256_hex(b"abc")
