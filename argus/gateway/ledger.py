"""Cost ledger and budget guard.

Why this module exists: the Definition of Done requires total LLM spend to be recorded and reported,
and ``ARGUS_BUDGET_USD`` must be enforced *before* a call (prompt §0.6). The ledger is an append-only
SQLite table of every call (including cache hits and failures), so spend and quota use are auditable
across processes. ``BudgetGuard`` refuses any call whose worst-case cost would push total spend past
the budget; with a budget of 0 that means every non-free or unknown-price model is refused.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from argus.gateway.errors import BudgetExceeded

CallStatus = Literal["ok", "error", "cache_hit"]


class LedgerEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    ts: float
    request_key: str
    role: str
    provider: str
    model_requested: str
    model_answered: str | None = None
    status: CallStatus
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    hypothetical_cost_usd: float | None = None
    latency_s: float = 0.0
    attempt: int = 0
    error: str | None = None
    rotated_from: str | None = None
    run_id: str | None = None


_COLUMNS = list(LedgerEntry.model_fields)


class Ledger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        cols = ", ".join(_COLUMNS)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(f"CREATE TABLE IF NOT EXISTS ledger ({cols})")
            self._conn.commit()

    def record(self, entry: LedgerEntry) -> None:
        row = entry.model_dump()
        placeholders = ", ".join("?" for _ in _COLUMNS)
        with self._lock:
            self._conn.execute(
                f"INSERT INTO ledger ({', '.join(_COLUMNS)}) VALUES ({placeholders})",
                [row[c] for c in _COLUMNS],
            )
            self._conn.commit()

    def total_cost(self) -> float:
        with self._lock:
            (total,) = self._conn.execute("SELECT COALESCE(SUM(cost_usd), 0) FROM ledger").fetchone()
        return float(total)

    def entries(self) -> list[LedgerEntry]:
        with self._lock:
            rows = self._conn.execute(f"SELECT {', '.join(_COLUMNS)} FROM ledger ORDER BY rowid").fetchall()
        return [LedgerEntry(**dict(zip(_COLUMNS, r, strict=True))) for r in rows]

    def summary(self) -> list[dict[str, Any]]:
        """Per provider/model/status: calls, tokens, actual and hypothetical cost."""
        q = (
            "SELECT provider, model_requested, status, COUNT(*), SUM(input_tokens), SUM(output_tokens),"
            " SUM(cost_usd), SUM(COALESCE(hypothetical_cost_usd, 0))"
            " FROM ledger GROUP BY provider, model_requested, status"
            " ORDER BY provider, model_requested, status"
        )
        with self._lock:
            rows = self._conn.execute(q).fetchall()
        keys = [
            "provider",
            "model",
            "status",
            "calls",
            "input_tokens",
            "output_tokens",
            "cost_usd",
            "hypothetical_cost_usd",
        ]
        return [dict(zip(keys, r, strict=True)) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class BudgetGuard:
    """Raises ``BudgetExceeded`` before a call that could overspend."""

    def __init__(self, budget_usd: float, ledger: Ledger) -> None:
        if budget_usd < 0:
            raise ValueError("budget must be >= 0")
        self.budget_usd = budget_usd
        self.ledger = ledger

    def check(self, target: str, worst_case_cost: float | None) -> None:
        if worst_case_cost is None:
            raise BudgetExceeded(
                f"{target}: price unknown and model not marked free in providers.yaml; "
                "refusing the call (fail closed)"
            )
        spent = self.ledger.total_cost()
        if spent + worst_case_cost > self.budget_usd + 1e-12:
            raise BudgetExceeded(
                f"{target}: worst-case cost ${worst_case_cost:.6f} + spent ${spent:.6f} "
                f"exceeds budget ${self.budget_usd:.6f}"
            )
