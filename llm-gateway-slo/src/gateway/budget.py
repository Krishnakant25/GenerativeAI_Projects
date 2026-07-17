"""Persistent per-key budget accounting (ARCHITECTURE.md step ②).

Budgets are checked *before* any provider call so an exhausted key costs nothing, and counters
**survive restarts** (SQLite-backed). Enforcement has two atomic steps under one lock:

- :meth:`admit` — reserve a request slot: reject if any budget is already met, else increment the
  request counter. Because the check-and-increment is atomic, no interleaving of concurrent
  requests can admit more than the request-per-day cap (the property tested with Hypothesis).
- :meth:`settle` — after the response, add the actual tokens/cost. Token/$ caps are enforced as
  "admit nothing once the counter has reached the limit"; an in-flight request may push a hair
  over (its token count isn't known until it returns), but no *new* request starts past the line.

Windows: requests/tokens are daily, cost is monthly (UTC). A new period is a new row starting at
zero, so budgets reset without any scheduled job.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import UTC, datetime

import aiosqlite

from gateway.config import BudgetSettings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS budget_counters (
    key_name   TEXT NOT NULL,
    kind       TEXT NOT NULL,   -- 'daily' | 'monthly'
    period     TEXT NOT NULL,   -- 'YYYY-MM-DD' | 'YYYY-MM'
    requests   INTEGER NOT NULL DEFAULT 0,
    tokens     INTEGER NOT NULL DEFAULT 0,
    cost_usd   REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (key_name, kind, period)
);
"""

_WARN_FRACTION = 0.8  # emit a budget-warning when a dimension crosses 80%


class BudgetExceeded(Exception):
    """A hard budget limit was already met; the request is rejected before any provider call."""

    def __init__(self, dimension: str, limit: float):
        super().__init__(f"budget exceeded: {dimension} (limit {limit})")
        self.dimension = dimension
        self.limit = limit


@dataclass
class _Counter:
    requests: int = 0
    tokens: int = 0
    cost_usd: float = 0.0


@dataclass
class Reservation:
    key_name: str
    day: str
    month: str


class BudgetLedger:
    def __init__(self, db_path: str, clock=time.time):
        self._db_path = db_path
        self._clock = clock
        self._db: aiosqlite.Connection | None = None
        self._cache: dict[tuple[str, str, str], _Counter] = {}
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        self._db = await aiosqlite.connect(self._db_path)
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.executescript(_SCHEMA)
        await self._db.commit()

    async def stop(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    def _periods(self) -> tuple[str, str]:
        dt = datetime.fromtimestamp(self._clock(), tz=UTC)
        return dt.strftime("%Y-%m-%d"), dt.strftime("%Y-%m")

    async def admit(self, key_name: str, budget: BudgetSettings) -> Reservation:
        """Atomically check budgets and reserve a request slot, or raise BudgetExceeded."""
        async with self._lock:
            day, month = self._periods()
            daily = await self._counter(key_name, "daily", day)
            monthly = await self._counter(key_name, "monthly", month)

            if budget.requests_per_day is not None and daily.requests >= budget.requests_per_day:
                raise BudgetExceeded("requests_per_day", budget.requests_per_day)
            if budget.tokens_per_day is not None and daily.tokens >= budget.tokens_per_day:
                raise BudgetExceeded("tokens_per_day", budget.tokens_per_day)
            if budget.usd_per_month is not None and monthly.cost_usd >= budget.usd_per_month:
                raise BudgetExceeded("usd_per_month", budget.usd_per_month)

            daily.requests += 1
            await self._persist(key_name, "daily", day, daily)
            return Reservation(key_name, day, month)

    async def settle(
        self, reservation: Reservation, tokens: int, cost_usd: float, budget: BudgetSettings
    ) -> list[str]:
        """Record actual usage. Returns the budget dimensions that *just* crossed 80%."""
        async with self._lock:
            daily = await self._counter(reservation.key_name, "daily", reservation.day)
            monthly = await self._counter(reservation.key_name, "monthly", reservation.month)

            before = (daily.tokens, monthly.cost_usd, daily.requests)
            daily.tokens += tokens
            monthly.cost_usd += cost_usd
            await self._persist(reservation.key_name, "daily", reservation.day, daily)
            await self._persist(reservation.key_name, "monthly", reservation.month, monthly)

            return self._newly_warned(budget, before, daily, monthly)

    async def snapshot(self, key_name: str) -> dict:
        """Current-period counters for a key (admin/status use)."""
        async with self._lock:
            day, month = self._periods()
            daily = await self._counter(key_name, "daily", day)
            monthly = await self._counter(key_name, "monthly", month)
            return {
                "requests_today": daily.requests,
                "tokens_today": daily.tokens,
                "cost_this_month": monthly.cost_usd,
            }

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _newly_warned(budget, before, daily, monthly) -> list[str]:
        prev_tokens, prev_cost, _ = before
        warned = []
        checks = [
            ("tokens_per_day", budget.tokens_per_day, prev_tokens, daily.tokens),
            ("usd_per_month", budget.usd_per_month, prev_cost, monthly.cost_usd),
        ]
        for dim, limit, prev, now in checks:
            if limit and prev < _WARN_FRACTION * limit <= now:
                warned.append(dim)
        return warned

    async def _counter(self, key_name: str, kind: str, period: str) -> _Counter:
        ck = (key_name, kind, period)
        cached = self._cache.get(ck)
        if cached is not None:
            return cached
        counter = _Counter()
        assert self._db is not None
        async with self._db.execute(
            "SELECT requests, tokens, cost_usd FROM budget_counters "
            "WHERE key_name=? AND kind=? AND period=?",
            ck,
        ) as cur:
            row = await cur.fetchone()
        if row is not None:
            counter = _Counter(requests=row[0], tokens=row[1], cost_usd=row[2])
        self._cache[ck] = counter
        return counter

    async def _persist(self, key_name: str, kind: str, period: str, counter: _Counter) -> None:
        assert self._db is not None
        await self._db.execute(
            "INSERT INTO budget_counters (key_name, kind, period, requests, tokens, cost_usd) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(key_name, kind, period) DO UPDATE SET "
            "requests=excluded.requests, tokens=excluded.tokens, cost_usd=excluded.cost_usd",
            (key_name, kind, period, counter.requests, counter.tokens, counter.cost_usd),
        )
        await self._db.commit()
