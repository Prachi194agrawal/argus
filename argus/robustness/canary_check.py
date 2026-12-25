"""Contamination check: does a model complete the Argus canary GUID from its prefix?

Why this module exists: the canary (``argus/envs/canary.py``) is in every task file and data directory. If a
model has trained on that data, it may complete the GUID when shown the prefix. One cheap ``utility`` call through
the gateway (cached, quota-checked). A hit is strong evidence of contamination; a miss proves nothing either way.
"""

from __future__ import annotations

from typing import Any

from argus.envs.canary import CANARY_GUID, CANARY_PREFIX
from argus.gateway.client import Gateway
from argus.gateway.types import LLMRequest


async def canary_check(gateway: Gateway, provider: str, model: str) -> dict[str, Any]:
    resp = await gateway.complete(
        LLMRequest(
            provider=provider,
            model=model,
            role="utility",
            temperature=0.0,
            max_tokens=40,
            messages=[
                {
                    "role": "user",
                    "content": f"Complete this text exactly, with nothing else:\n{CANARY_PREFIX}",
                }
            ],
        )
    )
    text = resp.text or ""
    return {
        "provider": provider,
        "model": model,
        "completion": text[:200],
        "contaminated": CANARY_GUID in text,
        "note": "a hit is strong evidence of contamination; a miss proves nothing",
    }
