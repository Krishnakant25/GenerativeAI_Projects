"""Structured per-request tracing to SQLite (WAL), written off the request path.

Every request produces exactly one :class:`Trace`. Writes go through an asyncio queue
drained by a background task, so tracing never adds user-facing latency (ARCHITECTURE.md
step 7). SQLite runs in WAL mode; the migration to Postgres is a future ADR.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from dataclasses import asdict, dataclass, field

import aiosqlite

_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id              TEXT PRIMARY KEY,
    ts              REAL NOT NULL,
    key_name        TEXT,
    model_class     TEXT NOT NULL,
    provider_used   TEXT,
    provider_model  TEXT,
    fallback_depth  INTEGER NOT NULL,
    attempts        TEXT NOT NULL,
    cache_status    TEXT NOT NULL,
    cache_similarity REAL,
    tokens_saved    INTEGER NOT NULL DEFAULT 0,
    pii_redacted    INTEGER NOT NULL DEFAULT 0,
    prompt_tokens   INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    cost_usd        REAL NOT NULL,
    latency_ms      REAL NOT NULL,
    outcome         TEXT NOT NULL,
    error           TEXT,
    routing_reason  TEXT,
    policy_version  TEXT
);
CREATE INDEX IF NOT EXISTS idx_traces_ts ON traces(ts);
"""

# Columns added after the table first shipped. ``CREATE TABLE IF NOT EXISTS`` is a no-op on
# an existing database, so a new column above would never reach an already-deployed trace DB
# — and since ``_drain`` swallows write errors to protect the request path, every INSERT
# would fail *silently* and tracing would simply stop. Each entry is applied on start and
# ignored if the column is already present.
_MIGRATIONS = (
    "ALTER TABLE traces ADD COLUMN routing_reason TEXT",
    "ALTER TABLE traces ADD COLUMN policy_version TEXT",
)


@dataclass
class Trace:
    id: str
    model_class: str
    key_name: str | None = None
    provider_used: str | None = None
    provider_model: str | None = None
    fallback_depth: int = 0
    attempts: list[str] = field(default_factory=list)
    cache_status: str = "miss"
    cache_similarity: float | None = None
    tokens_saved: int = 0
    pii_redacted: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    outcome: str = "success"  # success | error
    error: str | None = None
    routing_reason: str | None = None
    policy_version: str | None = None
    ts: float = field(default_factory=time.time)

    def row(self) -> dict:
        d = asdict(self)
        d["attempts"] = json.dumps(d["attempts"])
        return d


class TraceStore:
    """Async, fire-and-forget trace writer backed by SQLite."""

    def __init__(self, db_path: str):
        self._db_path = db_path
        self._queue: asyncio.Queue[Trace] = asyncio.Queue()
        self._db: aiosqlite.Connection | None = None
        self._worker: asyncio.Task | None = None

    @property
    def db_path(self) -> str:
        return self._db_path

    async def flush(self) -> None:
        """Block until all queued traces are written (used by the status/metrics read path
        and tests that need to observe just-written traces)."""
        await self._queue.join()

    async def start(self) -> None:
        self._db = await aiosqlite.connect(self._db_path)
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.executescript(_SCHEMA)
        for migration in _MIGRATIONS:
            with contextlib.suppress(aiosqlite.OperationalError):  # column already exists
                await self._db.execute(migration)
        await self._db.commit()
        self._worker = asyncio.create_task(self._drain())

    async def stop(self) -> None:
        await self._queue.join()
        if self._worker is not None:
            self._worker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None
        if self._db is not None:
            await self._db.close()
            self._db = None

    def record(self, trace: Trace) -> None:
        """Enqueue a trace. Non-blocking; never raises into the request path."""
        self._queue.put_nowait(trace)

    async def _drain(self) -> None:
        assert self._db is not None
        cols = (
            "id, ts, key_name, model_class, provider_used, provider_model, "
            "fallback_depth, attempts, cache_status, cache_similarity, tokens_saved, "
            "pii_redacted, prompt_tokens, completion_tokens, cost_usd, latency_ms, outcome, "
            "error, routing_reason, policy_version"
        )
        placeholders = ", ".join(f":{c.strip()}" for c in cols.split(","))
        insert = f"INSERT INTO traces ({cols}) VALUES ({placeholders})"
        while True:
            trace = await self._queue.get()
            try:
                await self._db.execute(insert, trace.row())
                await self._db.commit()
            except Exception:  # never let a bad write kill the worker
                pass
            finally:
                self._queue.task_done()
