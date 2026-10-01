# -*- coding: utf-8 -*-
"""Transactional SQLite event/state store for shadow and future live runs."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import socket
import uuid
from contextlib import contextmanager
from functools import wraps
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from .sqlite_connection import ClosingConnection


SCHEMA_VERSION = "runtime_store_v3"
DEFAULT_OWNER_LEASE_SECONDS = 180


class _TransactionConnection:
    """Borrowed connection: only the outer candle transaction may commit."""
    def __init__(self, connection):
        self.connection = connection

    def execute(self, statement, parameters=()):
        if statement.strip().upper().startswith("BEGIN"):
            return self.connection.execute("SELECT 1")
        return self.connection.execute(statement, parameters)

    def commit(self):
        pass

    def rollback(self):
        # The calling method re-raises; the outer owner rolls everything back.
        pass

    def close(self):
        pass

_RUN_STATUS_TRANSITIONS = {
    "SHADOW_OBSERVATION_ALLOWED": {"SHADOW_RUNNING", "SHADOW_PAUSED", "SHADOW_EXPIRED", "LIVE_INELIGIBLE", "NON_COMPARABLE"},
    "SHADOW_RUNNING": {"SHADOW_PAUSED", "SHADOW_EXPIRED", "LIVE_INELIGIBLE", "NON_COMPARABLE"},
    "SHADOW_PAUSED": {"SHADOW_RUNNING", "SHADOW_EXPIRED", "LIVE_INELIGIBLE", "NON_COMPARABLE"},
    "SHADOW_EXPIRED": {"LIVE_INELIGIBLE", "RESEARCH_MORE"},
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str,
                      allow_nan=False, separators=(",", ":"))


def _hash(value: Any) -> str:
    return hashlib.sha256(_dump(value).encode("utf-8")).hexdigest()


def _atomic_write(method):
    """Serialize ownership validation and mutation under the same SQLite lock."""
    @wraps(method)
    def guarded(self, *args, **kwargs):
        if getattr(self, "_transaction_connection", None) is not None:
            try:
                self._assert_owner(self._transaction_connection)
                return method(self, *args, **kwargs)
            except BaseException:
                self._transaction_failed = True
                raise
        with self.transaction():
            return method(self, *args, **kwargs)
    return guarded


class RuntimeStore:
    """Small single-writer SQLite store with idempotent event insertion.

    JSON/JSONL remains an export/compatibility surface.  New runtime code can
    commit event + current lifecycle + checkpoint in one transaction.
    """

    def __init__(
        self,
        runtime_dir: str | Path,
        *,
        runtime_id: str | None = None,
        owner_lease_seconds: int = DEFAULT_OWNER_LEASE_SECONDS,
    ):
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.runtime_dir / "runtime.sqlite3"
        self.runtime_id = runtime_id or self.runtime_dir.name
        self.owner_token = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex}"
        self.owner_lease_seconds = max(30, int(owner_lease_seconds))
        self._owner_required = False
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        if getattr(self, "_transaction_connection", None) is not None:
            return _TransactionConnection(self._transaction_connection)
        connection = sqlite3.connect(self.path, timeout=10.0, factory=ClosingConnection)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    @contextmanager
    def transaction(self):
        if getattr(self, "_transaction_connection", None) is not None:
            raise RuntimeError("nested runtime transaction")
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._transaction_connection = connection
            self._transaction_failed = False
            self._assert_owner(connection)
            yield
            if self._transaction_failed:
                raise RuntimeError('runtime transaction aborted after a failed write')
            self._assert_owner(connection)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            self._transaction_connection = None
            connection.close()

    def _assert_owner(self, connection):
        row = connection.execute(
            "SELECT owner_token,heartbeat_at FROM runtime_locks WHERE runtime_id=?",
            (self.runtime_id,),
        ).fetchone()
        if row is None and not self._owner_required:
            return  # Offline replay is allowed only when no process owns it.
        try:
            stamp = datetime.fromisoformat(row["heartbeat_at"])
            age = (datetime.fromisoformat(_now()) - stamp).total_seconds()
            valid = row["owner_token"] == self.owner_token and 0 <= age <= self.owner_lease_seconds
        except (TypeError, ValueError, KeyError):
            valid = False
        if not valid:
            raise RuntimeError(f"runtime owner lease lost or expired: {self.runtime_id}")

    @_atomic_write
    def save_paper_state(self, payload):
        connection = self._connect()
        try:
            connection.execute("INSERT OR REPLACE INTO runtime_meta(key,value) VALUES(?,?)",
                               ("paper_state:" + self.runtime_id, _dump(payload)))
            connection.commit()
        finally:
            connection.close()

    def load_paper_state(self):
        connection = self._connect()
        try:
            row = connection.execute("SELECT value FROM runtime_meta WHERE key=?",
                                     ("paper_state:" + self.runtime_id,)).fetchone()
            return json.loads(row["value"]) if row else None
        finally:
            connection.close()

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS runtime_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runtime_runs (
                    runtime_id TEXT PRIMARY KEY,
                    run_id TEXT,
                    candidate_id TEXT,
                    candidate_version TEXT,
                    bundle_id TEXT,
                    status TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runtime_locks (
                    runtime_id TEXT PRIMARY KEY,
                    owner_token TEXT NOT NULL,
                    acquired_at TEXT NOT NULL,
                    heartbeat_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS lifecycle_state (
                    lifecycle_key TEXT PRIMARY KEY,
                    runtime_id TEXT NOT NULL,
                    run_id TEXT,
                    candidate_version TEXT,
                    sleeve TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    state TEXT NOT NULL,
                    signal_candle_time TEXT,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runtime_events (
                    event_id TEXT PRIMARY KEY,
                    runtime_id TEXT NOT NULL,
                    run_id TEXT,
                    candidate_version TEXT,
                    lifecycle_key TEXT,
                    sleeve TEXT,
                    symbol TEXT,
                    signal_candle_time TEXT,
                    event_type TEXT NOT NULL,
                    event_time TEXT,
                    ingested_at TEXT NOT NULL,
                    monotonic_sequence INTEGER NOT NULL,
                    payload_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_runtime_events_time ON runtime_events(runtime_id, event_time, monotonic_sequence);
                CREATE INDEX IF NOT EXISTS idx_runtime_events_lifecycle ON runtime_events(lifecycle_key, event_time);
                CREATE TABLE IF NOT EXISTS recovery_checkpoints (
                    checkpoint_key TEXT PRIMARY KEY,
                    runtime_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    expected_next_candle TEXT,
                    last_processed_candle TEXT,
                    input_snapshot_hash TEXT,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS candle_input_snapshots (
                    snapshot_id TEXT PRIMARY KEY,
                    runtime_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    candle_time TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS parity_snapshots (
                    parity_id TEXT PRIMARY KEY,
                    runtime_id TEXT NOT NULL,
                    run_id TEXT,
                    candidate_version TEXT,
                    scenario_id TEXT,
                    signal_key TEXT,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runtime_health (
                    runtime_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    reason TEXT,
                    heartbeat_at TEXT,
                    payload_json TEXT NOT NULL
                );
                """
            )
            # Existing v1 stores are upgraded in place.  The lease heartbeat
            # is deliberately additive so a server restart does not require a
            # destructive runtime-state migration.
            columns = {
                str(row[1])
                for row in connection.execute("PRAGMA table_info(runtime_locks)").fetchall()
            }
            if "heartbeat_at" not in columns:
                connection.execute("ALTER TABLE runtime_locks ADD COLUMN heartbeat_at TEXT")
                connection.execute(
                    "UPDATE runtime_locks SET heartbeat_at=acquired_at WHERE heartbeat_at IS NULL"
                )
            event_columns = {row[1] for row in connection.execute("PRAGMA table_info(runtime_events)")}
            if "lifecycle_state_name" not in event_columns:
                connection.execute("ALTER TABLE runtime_events ADD COLUMN lifecycle_state_name TEXT")
            connection.execute("INSERT OR REPLACE INTO runtime_meta(key,value) VALUES('schema_version',?)", (SCHEMA_VERSION,))
            connection.commit()
        finally:
            connection.close()

    def acquire_owner(self) -> None:
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT owner_token, heartbeat_at, acquired_at FROM runtime_locks WHERE runtime_id=?",
                (self.runtime_id,),
            ).fetchone()
            if row and row["owner_token"] != self.owner_token:
                last_seen_raw = row["heartbeat_at"] or row["acquired_at"]
                try:
                    last_seen = datetime.fromisoformat(str(last_seen_raw))
                    if last_seen.tzinfo is None:
                        last_seen = last_seen.replace(tzinfo=timezone.utc)
                    age = (datetime.now(timezone.utc) - last_seen).total_seconds()
                except (TypeError, ValueError):
                    age = 0.0
                if age <= self.owner_lease_seconds:
                    raise RuntimeError(f"runtime already owned: {self.runtime_id}")
                # A stale owner is recoverable after a crash.  The new owner
                # gets a fresh token; the old process cannot heartbeat because
                # every heartbeat is conditional on this token.
            connection.execute(
                "INSERT OR REPLACE INTO runtime_locks(runtime_id,owner_token,acquired_at,heartbeat_at) VALUES(?,?,?,?)",
                (self.runtime_id, self.owner_token, _now(), _now()),
            )
            connection.commit()
            self._owner_required = True
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def heartbeat_owner(self) -> None:
        """Refresh the durable owner lease, failing closed on ownership loss."""

        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._assert_owner(connection)
            now = _now()
            cursor = connection.execute(
                "UPDATE runtime_locks SET heartbeat_at=? WHERE runtime_id=? AND owner_token=?",
                (now, self.runtime_id, self.owner_token),
            )
            connection.commit()
            if cursor.rowcount != 1:
                raise RuntimeError(f"runtime owner lease lost: {self.runtime_id}")
        finally:
            connection.close()

    def release_owner(self) -> None:
        connection = self._connect()
        try:
            connection.execute("DELETE FROM runtime_locks WHERE runtime_id=? AND owner_token=?", (self.runtime_id, self.owner_token))
            connection.commit()
        finally:
            connection.close()

    @_atomic_write
    def register_run(self, payload: dict[str, Any]) -> None:
        now = _now()
        next_status = str(payload.get("status", "STARTING"))
        connection = self._connect()
        try:
            existing = connection.execute("SELECT status FROM runtime_runs WHERE runtime_id=?", (self.runtime_id,)).fetchone()
            if existing:
                previous = str(existing["status"])
                if previous in _RUN_STATUS_TRANSITIONS and next_status != previous and next_status not in _RUN_STATUS_TRANSITIONS[previous]:
                    raise RuntimeError(f"invalid runtime status transition: {previous}->{next_status}")
            connection.execute(
                """INSERT OR REPLACE INTO runtime_runs
                (runtime_id,run_id,candidate_id,candidate_version,bundle_id,status,started_at,updated_at,payload_json)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                (self.runtime_id, payload.get("run_id"), payload.get("candidate_id"), payload.get("candidate_version"), payload.get("bundle_id"), next_status, payload.get("started_at", now), now, _dump(payload)),
            )
            connection.commit()
        finally:
            connection.close()

    @_atomic_write
    def update_run_status(self, status: str, *, payload: dict[str, Any] | None = None) -> None:
        current = self.get_run()
        if not current:
            raise RuntimeError("runtime run is not registered")
        merged = json.loads(current.get("payload_json") or "{}")
        merged.update(payload or {})
        merged["status"] = status
        self.register_run(merged)

    def get_run(self) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            row = connection.execute("SELECT * FROM runtime_runs WHERE runtime_id=?", (self.runtime_id,)).fetchone()
            return dict(row) if row else None
        finally:
            connection.close()

    def _next_sequence(self, connection: sqlite3.Connection) -> int:
        row = connection.execute("SELECT COALESCE(MAX(monotonic_sequence),0)+1 AS seq FROM runtime_events WHERE runtime_id=?", (self.runtime_id,)).fetchone()
        return int(row["seq"])

    def _event_exists(self, connection, key, event_type, payload, identity):
        row=connection.execute("SELECT * FROM runtime_events WHERE event_id=?",(key,)).fetchone()
        if row is None:
            return False
        if ((row["runtime_id"],row["event_type"],row["payload_hash"])!=(self.runtime_id,event_type,_hash(payload))
                or any(row[field] != value for field, value in identity.items())):
            raise RuntimeError("EVENT_ID_CONFLICT: reconciliation required")
        return True

    @_atomic_write
    def append_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        event_id: str | None = None,
        lifecycle_key: str | None = None,
        run_id: str | None = None,
        candidate_version: str | None = None,
        sleeve: str | None = None,
        symbol: str | None = None,
        signal_candle_time: str | None = None,
        event_time: str | None = None,
    ) -> str:
        body = dict(payload)
        identity = dict(lifecycle_key=lifecycle_key, run_id=run_id, candidate_version=candidate_version,
                        sleeve=sleeve, symbol=symbol, signal_candle_time=signal_candle_time,
                        event_time=event_time or signal_candle_time, lifecycle_state_name=None)
        key = event_id or _hash({"runtime_id": self.runtime_id, "event_type": event_type, **identity, "payload": body})
        now = _now()
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            if self._event_exists(connection,key,event_type,body,identity):
                connection.commit()
                return key
            sequence = self._next_sequence(connection)
            connection.execute(
                """INSERT OR IGNORE INTO runtime_events
                (event_id,runtime_id,run_id,candidate_version,lifecycle_key,sleeve,symbol,signal_candle_time,event_type,event_time,ingested_at,monotonic_sequence,payload_hash,payload_json)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (key, self.runtime_id, run_id, candidate_version, lifecycle_key, sleeve, symbol, signal_candle_time, event_type, event_time or signal_candle_time, now, sequence, _hash(body), _dump(body)),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return key

    @_atomic_write
    def commit_lifecycle(
        self,
        lifecycle_key: str,
        state: str,
        payload: dict[str, Any],
        *,
        event_type: str,
        event_time: str | None = None,
        signal_candle_time: str | None = None,
        run_id: str | None = None,
        candidate_version: str | None = None,
        sleeve: str | None = None,
        symbol: str | None = None,
        event_id: str | None = None,
    ) -> str:
        now = _now()
        identity = dict(lifecycle_key=lifecycle_key, run_id=run_id, candidate_version=candidate_version,
                        sleeve=sleeve, symbol=symbol, signal_candle_time=signal_candle_time,
                        event_time=event_time or signal_candle_time, lifecycle_state_name=state)
        event_key = event_id or _hash({"runtime_id": self.runtime_id, "event_type": event_type, **identity, "payload": payload})
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            if self._event_exists(connection,event_key,event_type,payload,identity):
                # An old event retry must not rewind a newer lifecycle state.
                connection.commit()
                return event_key
            sequence = self._next_sequence(connection)
            connection.execute(
                """INSERT OR REPLACE INTO lifecycle_state
                (lifecycle_key,runtime_id,run_id,candidate_version,sleeve,symbol,state,signal_candle_time,updated_at,payload_json)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (lifecycle_key, self.runtime_id, run_id, candidate_version, sleeve or "", symbol or "", state, signal_candle_time, now, _dump(payload)),
            )
            connection.execute(
                """INSERT OR IGNORE INTO runtime_events
                (event_id,runtime_id,run_id,candidate_version,lifecycle_key,sleeve,symbol,signal_candle_time,event_type,event_time,ingested_at,monotonic_sequence,payload_hash,payload_json,lifecycle_state_name)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (event_key, self.runtime_id, run_id, candidate_version, lifecycle_key, sleeve, symbol, signal_candle_time, event_type, event_time or signal_candle_time, now, sequence, _hash(payload), _dump(payload),state),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return event_key

    @_atomic_write
    def set_checkpoint(self, symbol: str, *, last_processed_candle: str | None, expected_next_candle: str | None, status: str, input_snapshot_hash: str | None = None, payload: dict[str, Any] | None = None, lifecycle_key: str | None = None) -> None:
        # A checkpoint is scoped to the lifecycle, not merely the coin.  The
        # optional lifecycle key keeps the v1 call shape compatible while
        # preventing a 1H sideways sleeve from advancing a 5M high-vol sleeve.
        key = f"{self.runtime_id}:{lifecycle_key or symbol}"
        checkpoint_payload = dict(payload or {})
        if lifecycle_key:
            checkpoint_payload.setdefault("lifecycle_key", lifecycle_key)
        connection = self._connect()
        try:
            connection.execute(
                """INSERT OR REPLACE INTO recovery_checkpoints
                (checkpoint_key,runtime_id,symbol,expected_next_candle,last_processed_candle,input_snapshot_hash,status,updated_at,payload_json)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                (key, self.runtime_id, symbol, expected_next_candle, last_processed_candle, input_snapshot_hash, status, _now(), _dump(checkpoint_payload)),
            )
            connection.commit()
        finally:
            connection.close()

    def get_checkpoint(self, symbol: str, *, lifecycle_key: str | None = None) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            row = connection.execute("SELECT * FROM recovery_checkpoints WHERE checkpoint_key=?", (f"{self.runtime_id}:{lifecycle_key or symbol}",)).fetchone()
            return dict(row) if row else None
        finally:
            connection.close()

    def list_checkpoints(self) -> list[dict[str, Any]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT * FROM recovery_checkpoints WHERE runtime_id=? ORDER BY updated_at",
                (self.runtime_id,),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()

    @_atomic_write
    def set_health(self, status: str, reason: str | None = None, payload: dict[str, Any] | None = None) -> None:
        connection = self._connect()
        try:
            connection.execute(
                "INSERT OR REPLACE INTO runtime_health(runtime_id,status,reason,heartbeat_at,payload_json) VALUES(?,?,?,?,?)",
                (self.runtime_id, status, reason, _now(), _dump(payload or {})),
            )
            connection.commit()
        finally:
            connection.close()

    def get_health(self) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            row = connection.execute("SELECT * FROM runtime_health WHERE runtime_id=?", (self.runtime_id,)).fetchone()
            return dict(row) if row else None
        finally:
            connection.close()

    @_atomic_write
    def add_candle_input_snapshot(
        self,
        *,
        snapshot_id: str,
        symbol: str,
        candle_time: str,
        input_hash: str,
        payload: dict[str, Any],
    ) -> None:
        """Persist the complete decision-input fingerprint used by replay."""

        connection = self._connect()
        try:
            serialized = _dump(payload)
            existing = connection.execute(
                "SELECT * FROM candle_input_snapshots WHERE snapshot_id=?",
                (snapshot_id,),
            ).fetchone()
            if existing:
                if (str(existing["input_hash"]) != str(input_hash) or str(existing["payload_json"]) != serialized
                        or (existing['runtime_id'],existing['symbol'],existing['candle_time']) != (self.runtime_id,symbol,candle_time)):
                    raise RuntimeError(f"immutable candle input snapshot conflict: {snapshot_id}")
                return
            connection.execute(
                """INSERT INTO candle_input_snapshots
                (snapshot_id,runtime_id,symbol,candle_time,input_hash,payload_json,created_at)
                VALUES(?,?,?,?,?,?,?)""",
                (snapshot_id, self.runtime_id, symbol, candle_time, input_hash, serialized, _now()),
            )
            connection.commit()
        finally:
            connection.close()

    @_atomic_write
    def compact_candle_input_snapshots(self) -> int:
        """Replace legacy full-row snapshot payloads with indexed metadata.

        Older workers stored the complete 220-bar feature frame in SQLite even
        though the immutable JSON replay snapshot already contains that data.
        Compaction keeps the input hash and enough lineage to locate the JSON
        artifact, while leaving event/state rows untouched.  The caller may
        run ``VACUUM`` afterwards (the maintenance script does so after making
        a backup) to reclaim pages from an already oversized database.
        """

        connection = self._connect()
        changed = 0
        try:
            rows = connection.execute(
                "SELECT snapshot_id,symbol,candle_time,input_hash,payload_json "
                "FROM candle_input_snapshots WHERE runtime_id=?",
                (self.runtime_id,),
            ).fetchall()
            for row in rows:
                try:
                    payload = json.loads(row["payload_json"] or "{}")
                except (TypeError, ValueError, json.JSONDecodeError):
                    payload = {}
                if not isinstance(payload, dict):
                    continue
                has_full_rows = "rows" in payload
                has_legacy_compact_shape = (
                    payload.get("storage") == "replay_snapshot_json"
                    or "snapshot_id" in payload
                )
                if not has_full_rows and not has_legacy_compact_shape:
                    continue
                rows_value = payload.get("rows")
                # Use the exact canonical payload emitted by
                # ``LiveTradingBot._write_replay_snapshot``.  Otherwise a
                # restart that re-evaluates the latest closed candle sees the
                # same input hash but a different storage-metadata shape and
                # correctly (yet unnecessarily) raises an immutable conflict.
                snapshot_path = payload.get("snapshot_path")
                identity = str(row["snapshot_id"]).split(":")
                if not snapshot_path and len(identity) >= 4:
                    snapshot_path = (
                        f"replay_snapshots/{identity[-3]}_{identity[-2]}_"
                        f"{identity[-1][:16]}.json"
                    )
                elif not snapshot_path and len(identity) >= 3:
                    snapshot_path = f"replay_snapshots/{identity[-2]}_{identity[-1]}.json"
                compact = {
                    "snapshot_path": snapshot_path,
                    "symbol": row["symbol"],
                    "candle_time": row["candle_time"],
                    "columns": payload.get("columns") or [],
                    "row_count": (
                        len(rows_value)
                        if isinstance(rows_value, list)
                        else payload.get("row_count")
                    ),
                    "input_hash": row["input_hash"],
                }
                serialized = _dump(compact)
                if str(row["payload_json"]) == serialized:
                    continue
                connection.execute(
                    "UPDATE candle_input_snapshots SET payload_json=? "
                    "WHERE snapshot_id=? AND runtime_id=?",
                    (serialized, row["snapshot_id"], self.runtime_id),
                )
                changed += 1
            connection.commit()
            return changed
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @_atomic_write
    def add_parity_snapshot(self, payload: dict[str, Any]) -> str:
        """Store an immutable parity observation with explicit scenario scope."""

        parity_id = str(payload.get("parity_id") or _hash(payload))
        connection = self._connect()
        try:
            existing = connection.execute('SELECT runtime_id,payload_json FROM parity_snapshots WHERE parity_id=?', (parity_id,)).fetchone()
            if existing and (existing['runtime_id'],existing['payload_json']) != (self.runtime_id,_dump(payload)):
                raise RuntimeError('immutable parity snapshot conflict')
            connection.execute(
                """INSERT OR IGNORE INTO parity_snapshots
                (parity_id,runtime_id,run_id,candidate_version,scenario_id,signal_key,status,payload_json,created_at)
                VALUES(?,?,?,?,?,?,?,?,?)""",
                (parity_id, self.runtime_id, payload.get("run_id"), payload.get("candidate_version"), payload.get("scenario_id"), payload.get("signal_key"), payload.get("status", "OBSERVED"), _dump(payload), _now()),
            )
            connection.commit()
        finally:
            connection.close()
        return parity_id

    def lifecycle_rows(self, *, symbol: str | None = None) -> list[dict[str, Any]]:
        connection = self._connect()
        try:
            if symbol:
                rows = connection.execute("SELECT * FROM lifecycle_state WHERE runtime_id=? AND symbol=? ORDER BY updated_at", (self.runtime_id, symbol)).fetchall()
            else:
                rows = connection.execute("SELECT * FROM lifecycle_state WHERE runtime_id=? ORDER BY updated_at", (self.runtime_id,)).fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()

    def recent_events(self, *, limit: int = 200, offset: int = 0) -> list[dict[str, Any]]:
        connection = self._connect()
        try:
            rows = connection.execute("SELECT * FROM runtime_events WHERE runtime_id=? ORDER BY monotonic_sequence DESC LIMIT ? OFFSET ?", (self.runtime_id, int(limit), int(offset))).fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()
