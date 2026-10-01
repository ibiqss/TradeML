#!/usr/bin/env python3
"""Recover a durable shadow-runtime owner lease after a crashed worker.

This is an operator maintenance command.  It never stops a process and it
fails closed when the heartbeat PID is still alive.  Use ``--force`` only
after verifying the worker is not running; the command writes an audit record
before deleting the stale SQLite lease.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _parse_time(value: object) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        # Windows does not implement the POSIX signal-0 probe consistently
        # (it may return ERROR_INVALID_PARAMETER for an exited PID).  Query
        # the process table explicitly; the PID is parsed as an integer so it
        # cannot become a shell argument injection.
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", f"Get-Process -Id {pid}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return True
        if result.returncode not in {1, 2}:
            raise RuntimeError(f"cannot verify runtime heartbeat PID {pid}: {result.stderr.strip()}")
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError as exc:
        raise RuntimeError(f"cannot verify runtime heartbeat PID {pid}") from exc
    return True


def recover(runtime_dir: Path, *, force: bool = False, min_age_seconds: int = 120) -> dict[str, Any]:
    runtime_dir = runtime_dir.resolve()
    database = runtime_dir / "runtime.sqlite3"
    if not database.is_file():
        raise FileNotFoundError(database)

    heartbeat_path = runtime_dir / "heartbeat.json"
    heartbeat: dict[str, Any] = {}
    if heartbeat_path.exists():
        payload = json.loads(heartbeat_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            heartbeat = payload

    pid_value = heartbeat.get("pid")
    try:
        pid = int(pid_value) if pid_value is not None else None
    except (TypeError, ValueError):
        pid = None
    if _pid_alive(pid):
        raise RuntimeError(f"runtime heartbeat PID is still alive: {pid}")

    connection = sqlite3.connect(database, timeout=30.0)
    connection.row_factory = sqlite3.Row
    try:
        row = connection.execute(
            "SELECT runtime_id,owner_token,acquired_at,heartbeat_at FROM runtime_locks WHERE runtime_id=?",
            (runtime_dir.name,),
        ).fetchone()
        if row is None:
            return {"runtime": str(runtime_dir), "status": "NO_LEASE", "audit_path": None}

        last_seen = _parse_time(row["heartbeat_at"] or row["acquired_at"])
        age_seconds = (
            max(0.0, (datetime.now(timezone.utc) - last_seen).total_seconds())
            if last_seen is not None
            else None
        )
        if not force and (age_seconds is None or age_seconds < int(min_age_seconds)):
            raise RuntimeError(
                f"owner lease is not old enough for automatic recovery: age={age_seconds!r}s; "
                f"use --force only after verifying the worker is stopped"
            )

        now = datetime.now(timezone.utc).isoformat()
        audit = {
            "schema_version": "runtime-owner-recovery-v1",
            "recovered_at": now,
            "runtime": str(runtime_dir),
            "runtime_id": str(row["runtime_id"]),
            "heartbeat_pid": pid,
            "heartbeat_status": heartbeat.get("status"),
            "lease_acquired_at": row["acquired_at"],
            "lease_heartbeat_at": row["heartbeat_at"],
            "lease_age_seconds": age_seconds,
            "forced": bool(force),
            "reason": "worker_not_alive_and_operator_requested_lease_recovery",
        }
        audit_path = runtime_dir / f"runtime_owner_recovery_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        connection.execute(
            "DELETE FROM runtime_locks WHERE runtime_id=? AND owner_token=?",
            (row["runtime_id"], row["owner_token"]),
        )
        connection.commit()
        audit["status"] = "RECOVERED"
        audit_path.write_text(json.dumps({**audit, "audit_path": str(audit_path)}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return {**audit, "audit_path": str(audit_path)}
    finally:
        connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime_dir", type=Path)
    parser.add_argument("--force", action="store_true", help="recover immediately after external process verification")
    parser.add_argument("--min-age-seconds", type=int, default=120)
    args = parser.parse_args()
    if args.min_age_seconds < 0:
        parser.error("--min-age-seconds cannot be negative")
    try:
        result = recover(args.runtime_dir, force=bool(args.force), min_age_seconds=int(args.min_age_seconds))
    except Exception as exc:
        print(f"RUNTIME_OWNER_RECOVERY_BLOCKED: {exc}")
        return 2
    print("RUNTIME_OWNER_RECOVERY_OK " + json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
