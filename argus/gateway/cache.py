"""On-disk response cache (SQLite).

Why this module exists: on free tiers a repeated call wastes scarce daily quota, and replaying a
run must not need the network. Every successful response is stored under its request's content hash
(``LLMRequest.cache_key``), so identical calls are free, instant and reproducible. SQLite (stdlib)
was chosen over ``diskcache`` to avoid a dependency; WAL mode keeps readers and writers concurrent.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from argus.gateway.types import LLMResponse


class ResponseCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS cache ("
                " key TEXT PRIMARY KEY, response TEXT NOT NULL, created_at REAL NOT NULL)"
            )
            self._conn.commit()

    def get(self, key: str) -> LLMResponse | None:
        with self._lock:
            row = self._conn.execute("SELECT response FROM cache WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        stored = LLMResponse.model_validate_json(row[0])
        # A cache hit costs nothing and takes no provider time.
        return stored.model_copy(update={"cached": True, "cost_usd": 0.0, "latency_s": 0.0})

    def put(self, key: str, response: LLMResponse) -> None:
        payload = response.model_copy(update={"cached": False, "headers": {}}).model_dump_json()
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO cache (key, response, created_at) VALUES (?, ?, ?)",
                (key, payload, time.time()),
            )
            self._conn.commit()

    def __len__(self) -> int:
        with self._lock:
            (n,) = self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()
        return int(n)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
