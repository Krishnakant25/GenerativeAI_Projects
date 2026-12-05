"""Durable service state in one SQLite file: audit log, model registry.

SQLite because the service is single-tenant and must run air-gapped with nothing to
administer. Every method opens its own connection, so the objects are safe to share
between request threads and between the API and scheduler processes.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY, ts TEXT NOT NULL, actor TEXT NOT NULL, operation TEXT NOT NULL,
    request TEXT NOT NULL, status TEXT NOT NULL, error TEXT, result_sha256 TEXT,
    duration_ms REAL NOT NULL, prev_hash TEXT NOT NULL, hash TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS models (
    kind TEXT NOT NULL, name TEXT NOT NULL, version INTEGER NOT NULL, created TEXT NOT NULL,
    fingerprint TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY (kind, name, version));
CREATE TABLE IF NOT EXISTS active (
    kind TEXT NOT NULL, name TEXT NOT NULL, version INTEGER NOT NULL, PRIMARY KEY (kind, name));
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, operation TEXT NOT NULL, payload TEXT NOT NULL, actor TEXT NOT NULL,
    status TEXT NOT NULL, result TEXT, error TEXT, created TEXT NOT NULL, started TEXT,
    finished TEXT);
"""

GENESIS = "0" * 64
MAX_STORED_REQUEST = 20_000


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # executescript commits on its own, so it runs outside the transaction wrapper.
        con = sqlite3.connect(self.path, timeout=30)
        try:
            con.execute("PRAGMA journal_mode=WAL")  # readers never block the writer
            con.executescript(SCHEMA)
        finally:
            con.close()

    @contextmanager
    def connect(self, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        """A transaction: committed on success, rolled back on error, always closed.

        immediate=True takes the write lock up front, for read-then-write sequences.
        """
        con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        con.row_factory = sqlite3.Row
        try:
            con.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            yield con
            con.execute("COMMIT")
        except BaseException:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()


# ---------- audit log ----------

_HASHED = ("seq", "ts", "actor", "operation", "request", "status", "error", "result_sha256",
           "duration_ms", "prev_hash")  # fmt: skip


def _record_hash(rec: dict) -> str:
    return sha256(canonical([rec[k] for k in _HASHED]))


class AuditLog:
    """Append-only, hash-chained log: each record commits to the one before it.

    `verify` detects any edited, reordered or removed record. It cannot detect removal of
    the newest records unless the head hash it returns is also kept somewhere else.
    """

    def __init__(self, db: Database):
        self.db = db

    def append(self, actor: str, operation: str, request, status: str, error: str | None,
               result_sha256: str | None, duration_ms: float) -> int:  # fmt: skip
        body = canonical(request)
        if len(body) > MAX_STORED_REQUEST:
            body = canonical({"_sha256": sha256(body), "_bytes": len(body)})
        with self.db.connect(immediate=True) as con:
            last = con.execute("SELECT seq, hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
            rec = {
                "seq": (last["seq"] + 1) if last else 1,
                "ts": now_iso(),
                "actor": actor,
                "operation": operation,
                "request": body,
                "status": status,
                "error": error,
                "result_sha256": result_sha256,
                "duration_ms": round(float(duration_ms), 3),
                "prev_hash": last["hash"] if last else GENESIS,
            }
            rec["hash"] = _record_hash(rec)
            cols = ", ".join(rec)
            marks = ", ".join(f":{c}" for c in rec)
            con.execute(f"INSERT INTO audit ({cols}) VALUES ({marks})", rec)
        return rec["seq"]

    def tail(self, limit: int = 50) -> list[dict]:
        with self.db.connect() as con:
            rows = con.execute("SELECT * FROM audit ORDER BY seq DESC LIMIT ?", (limit,))
            return [dict(r) for r in rows]

    def verify(self) -> dict:
        prev, expected, count = GENESIS, 1, 0
        with self.db.connect() as con:
            for row in con.execute("SELECT * FROM audit ORDER BY seq"):
                rec = dict(row)
                bad = (
                    rec["seq"] != expected
                    or rec["prev_hash"] != prev
                    or rec["hash"] != _record_hash(rec)
                )
                if bad:
                    return {"ok": False, "records": count, "first_bad_seq": expected, "head": prev}
                prev, expected, count = rec["hash"], expected + 1, count + 1
        return {"ok": True, "records": count, "first_bad_seq": None, "head": prev}


# ---------- versioned model registry ----------


class Registry:
    """Immutable, numbered versions per (kind, name), plus one 'active' pointer.

    Registering identical inputs (same fingerprint) returns the existing version, which is
    also how expensive fits are cached. `promote` moves the pointer, e.g. to roll back.
    """

    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def _out(row: sqlite3.Row, active: int | None) -> dict:
        d = dict(row)
        d["payload"] = json.loads(d["payload"])
        d["active"] = d["version"] == active
        return d

    @staticmethod
    def _active(con, kind: str, name: str) -> int | None:
        r = con.execute(
            "SELECT version FROM active WHERE kind = ? AND name = ?", (kind, name)
        ).fetchone()
        return r["version"] if r else None

    def find(self, kind: str, name: str, fingerprint: str) -> dict | None:
        with self.db.connect() as con:
            row = con.execute(
                "SELECT * FROM models WHERE kind = ? AND name = ? AND fingerprint = ?",
                (kind, name, fingerprint),
            ).fetchone()
            return self._out(row, self._active(con, kind, name)) if row else None

    def register(self, kind: str, name: str, payload: dict, fingerprint: str,
                 activate: bool = True) -> dict:  # fmt: skip
        with self.db.connect(immediate=True) as con:
            row = con.execute(
                "SELECT * FROM models WHERE kind = ? AND name = ? AND fingerprint = ?",
                (kind, name, fingerprint),
            ).fetchone()
            if row is None:
                v = con.execute(
                    "SELECT COALESCE(MAX(version), 0) + 1 AS v FROM models "
                    "WHERE kind = ? AND name = ?",
                    (kind, name),
                ).fetchone()["v"]
                con.execute(
                    "INSERT INTO models VALUES (?, ?, ?, ?, ?, ?)",
                    (kind, name, v, now_iso(), fingerprint, canonical(payload)),
                )
                if activate:
                    con.execute(
                        "INSERT INTO active VALUES (?, ?, ?) ON CONFLICT (kind, name) "
                        "DO UPDATE SET version = excluded.version",
                        (kind, name, v),
                    )
                row = con.execute(
                    "SELECT * FROM models WHERE kind = ? AND name = ? AND version = ?",
                    (kind, name, v),
                ).fetchone()
            return self._out(row, self._active(con, kind, name))

    def get(self, kind: str, name: str, version: int | None = None) -> dict | None:
        with self.db.connect() as con:
            active = self._active(con, kind, name)
            v = version if version is not None else active
            if v is None:
                return None
            row = con.execute(
                "SELECT * FROM models WHERE kind = ? AND name = ? AND version = ?",
                (kind, name, v),
            ).fetchone()
            return self._out(row, active) if row else None

    def list(self) -> list[dict]:
        q = """SELECT m.kind, m.name, m.version, m.created,
                      COALESCE(m.version = a.version, 0) AS active
               FROM models m LEFT JOIN active a ON a.kind = m.kind AND a.name = m.name
               ORDER BY m.kind, m.name, m.version DESC"""
        with self.db.connect() as con:
            return [dict(r) | {"active": bool(r["active"])} for r in con.execute(q)]

    def promote(self, kind: str, name: str, version: int) -> bool:
        with self.db.connect(immediate=True) as con:
            exists = con.execute(
                "SELECT 1 FROM models WHERE kind = ? AND name = ? AND version = ?",
                (kind, name, version),
            ).fetchone()
            if not exists:
                return False
            con.execute(
                "INSERT INTO active VALUES (?, ?, ?) ON CONFLICT (kind, name) "
                "DO UPDATE SET version = excluded.version",
                (kind, name, version),
            )
            return True
