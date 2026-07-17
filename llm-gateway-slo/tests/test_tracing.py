"""TraceStore schema migrations against already-deployed databases.

`_SCHEMA` uses CREATE TABLE IF NOT EXISTS, which is a no-op on an existing file — so a
column added there alone never reaches a deployed trace DB. Because `_drain` deliberately
swallows write errors to protect the request path, the INSERT would then fail *silently*
and tracing would simply stop. `_MIGRATIONS` is what prevents that, and this is its guard.
"""

from __future__ import annotations

import sqlite3

import aiosqlite

from gateway.tracing import Trace, TraceStore

# The traces table as it shipped before routing_reason / policy_version existed.
_OLD_SCHEMA = """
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
    error           TEXT
);
"""


def _make_old_db(path: str) -> None:
    con = sqlite3.connect(path)
    con.executescript(_OLD_SCHEMA)
    con.execute(
        "INSERT INTO traces (id, ts, model_class, fallback_depth, attempts, cache_status,"
        " prompt_tokens, completion_tokens, cost_usd, latency_ms, outcome)"
        " VALUES ('pre-existing', 1.0, 'chat-default', 0, '[]', 'miss', 1, 1, 0.0, 5.0, 'success')"
    )
    con.commit()
    con.close()


async def test_start_upgrades_a_preexisting_db_and_keeps_writing(tmp_path):
    db_path = str(tmp_path / "old.db")
    _make_old_db(db_path)

    store = TraceStore(db_path)
    await store.start()
    try:
        store.record(
            Trace(
                id="post-upgrade",
                model_class="tier-standard",
                routing_reason="static:standard",
                policy_version="static-v0",
            )
        )
        await store.flush()
    finally:
        await store.stop()

    async with aiosqlite.connect(db_path) as db:
        db.row_factory = aiosqlite.Row
        rows = {r["id"]: r for r in await (await db.execute("SELECT * FROM traces")).fetchall()}

    # The new trace was persisted, not silently dropped by the exception-swallowing drain.
    assert rows["post-upgrade"]["routing_reason"] == "static:standard"
    assert rows["post-upgrade"]["policy_version"] == "static-v0"
    # And the history already on disk survived the upgrade.
    assert rows["pre-existing"]["routing_reason"] is None


async def test_start_is_idempotent_across_restarts(tmp_path):
    """Migrations re-run on every start; the second pass must not raise on existing columns."""
    db_path = str(tmp_path / "restart.db")
    _make_old_db(db_path)

    for _ in range(3):
        store = TraceStore(db_path)
        await store.start()
        await store.stop()

    async with aiosqlite.connect(db_path) as db:
        cols = [r[1] for r in await (await db.execute("PRAGMA table_info(traces)")).fetchall()]
    assert cols.count("routing_reason") == 1
