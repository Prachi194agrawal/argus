"""Persistent per-provider rate limiter (RPM / RPD / TPM / TPD).

Why this module exists: free tiers (ADR-0006) allow very few requests per day, and hitting a 429
wastes quota (some providers count failed requests). The gateway therefore enforces the limits
*itself*, before calling. Usage is stored in SQLite so counts survive restarts and are shared by every
process using the same state directory.

Behaviour:
- per-minute limits make the caller *wait* (up to ``max_wait_s``), because they free up quickly;
- per-day limits raise ``QuotaExhausted`` with the time the window resets, because waiting hours
  inside a call is never what we want: the run queue pauses and resumes instead.

Days start at midnight in each provider's own time zone (e.g. Gemini: America/Los_Angeles).
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from argus.gateway.errors import QuotaExhausted
from argus.gateway.providers import Limits

MINUTE = 60.0


@dataclass(frozen=True)
class Scope:
    """A bucket of usage: ``key`` is e.g. ``"groq/openai/gpt-oss-120b"`` or ``"openrouter/*"``."""

    key: str
    limits: Limits
    tz: str = "UTC"


def day_bounds(now: float, tz: str) -> tuple[float, float]:
    """(start, end) epoch seconds of the calendar day containing ``now`` in time zone ``tz``."""
    zone = ZoneInfo(tz)
    local = datetime.fromtimestamp(now, zone)
    start = datetime.combine(local.date(), datetime.min.time(), tzinfo=zone)
    end = datetime.combine(local.date() + timedelta(days=1), datetime.min.time(), tzinfo=zone)
    return start.timestamp(), end.timestamp()


class RateLimiter:
    def __init__(
        self,
        path: str | Path,
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        max_wait_s: float = 120.0,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._sleep = sleep
        self.max_wait_s = max_wait_s
        self._db_lock = threading.Lock()
        self._lock = asyncio.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        with self._db_lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS usage ("
                " id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT NOT NULL,"
                " ts REAL NOT NULL, tokens INTEGER NOT NULL)"
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS usage_scope_ts ON usage (scope, ts)")
            self._conn.commit()

    # ------------------------------------------------------------------ queries
    def _rows_since(self, scope: str, since: float) -> list[tuple[float, int]]:
        with self._db_lock:
            rows = self._conn.execute(
                "SELECT ts, tokens FROM usage WHERE scope = ? AND ts >= ? ORDER BY ts",
                (scope, since),
            ).fetchall()
        return [(float(ts), int(tok)) for ts, tok in rows]

    def usage_today(self, scope: Scope) -> tuple[int, int]:
        """(requests, tokens) used so far in the scope's current day."""
        start, _ = day_bounds(self._clock(), scope.tz)
        rows = self._rows_since(scope.key, start)
        return len(rows), sum(t for _, t in rows)

    def remaining_today(self, scope: Scope) -> tuple[int | None, int | None]:
        """(requests, tokens) left today; ``None`` means unlimited."""
        req, tok = self.usage_today(scope)
        lim = scope.limits
        return (
            None if lim.rpd is None else max(0, lim.rpd - req),
            None if lim.tpd is None else max(0, lim.tpd - tok),
        )

    # ------------------------------------------------------------------ core
    def _wait_needed(self, scope: Scope, now: float, est_tokens: int) -> float:
        """Seconds to wait for minute windows; raises for day windows or impossible requests."""
        lim = scope.limits
        start, end = day_bounds(now, scope.tz)
        day = self._rows_since(scope.key, start)
        if lim.rpd is not None and len(day) >= lim.rpd:
            raise QuotaExhausted(
                f"{scope.key}: daily request limit {lim.rpd} reached",
                target=scope.key,
                window="requests/day",
                retry_at=end,
            )
        if lim.tpd is not None and sum(t for _, t in day) + est_tokens > lim.tpd:
            raise QuotaExhausted(
                f"{scope.key}: daily token limit {lim.tpd} would be exceeded",
                target=scope.key,
                window="tokens/day",
                retry_at=end,
            )
        if lim.tpm is not None and est_tokens > lim.tpm:
            raise QuotaExhausted(
                f"{scope.key}: one request (~{est_tokens} tokens) exceeds "
                f"the per-minute token limit {lim.tpm}",
                target=scope.key,
                window="tokens/minute",
                retry_at=None,
            )
        # The minute window can cross midnight, so query it separately from the day window.
        minute = [(ts, tok) for ts, tok in self._rows_since(scope.key, now - MINUTE) if ts > now - MINUTE]
        wait = 0.0
        if lim.rpm is not None and len(minute) >= lim.rpm:
            # wait until enough of the oldest requests leave the window
            oldest = minute[len(minute) - lim.rpm][0]
            wait = max(wait, oldest + MINUTE - now)
        if lim.tpm is not None:
            used = sum(t for _, t in minute)
            for ts, tok in minute:
                if used + est_tokens <= lim.tpm:
                    break
                used -= tok
                wait = max(wait, ts + MINUTE - now)
        return wait

    async def acquire(self, scopes: Sequence[Scope], est_tokens: int) -> list[int]:
        """Block until every scope allows one more request; record it. Returns reservation IDs."""
        async with self._lock:
            while True:
                now = self._clock()
                wait = max((self._wait_needed(s, now, est_tokens) for s in scopes), default=0.0)
                if wait <= 0:
                    with self._db_lock:
                        ids = []
                        for s in scopes:
                            cur = self._conn.execute(
                                "INSERT INTO usage (scope, ts, tokens) VALUES (?, ?, ?)",
                                (s.key, now, est_tokens),
                            )
                            ids.append(int(cur.lastrowid or 0))
                        self._conn.commit()
                    return ids
                if wait > self.max_wait_s:
                    raise QuotaExhausted(
                        f"per-minute limit needs a {wait:.0f}s wait (> max {self.max_wait_s:.0f}s)",
                        target=",".join(s.key for s in scopes),
                        window="minute",
                        retry_at=now + wait,
                    )
                await self._sleep(wait + 0.01)

    def settle(self, reservation_ids: Sequence[int], actual_tokens: int) -> None:
        """Replace the estimated token count with the real one (request count stays)."""
        with self._db_lock:
            self._conn.executemany(
                "UPDATE usage SET tokens = ? WHERE id = ?",
                [(actual_tokens, rid) for rid in reservation_ids],
            )
            self._conn.commit()

    def close(self) -> None:
        with self._db_lock:
            self._conn.close()
