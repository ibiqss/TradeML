"""Small, local-first persistence helpers for runtime state.

Shadow mode must survive a machine restart just like a paper broker would.
These helpers write a complete snapshot to a temporary file, flush it to the
OS, keep a last-known-good backup, and then atomically replace the live file.
They intentionally do not use a database or network service.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def freeze_sqlite(source, destination):
    """Consistent committed backup, atomically published without overwriting."""
    import sqlite3
    import tempfile
    origin,target = Path(source).absolute(),Path(destination).absolute()
    for item in (origin,target):
        if any(p.is_symlink() or (p.exists() and getattr(p,"is_junction",lambda:False)()) for p in (item,*item.parents)):
            raise ValueError("SQLite snapshot cannot follow a reparse path")
    if not origin.is_file() or not target.parent.is_dir(): raise ValueError("existing SQLite source/target parent required")
    if target == origin or target.exists(): raise FileExistsError("immutable SQLite snapshot destination must be new")
    with tempfile.TemporaryDirectory(prefix="sqlite-snapshot-",dir=target.parent) as directory:
        staged = Path(directory)/"snapshot.sqlite3"
        original = sqlite3.connect(origin.as_uri()+"?mode=ro",uri=True)
        copied = sqlite3.connect(staged)
        try:
            original.backup(copied)
            # A deserialized immutable research input has no WAL sidecar.
            # Convert the BACKUP only; never change the collector's mode.
            copied.execute("PRAGMA journal_mode=DELETE")
            copied.commit()
        finally:
            original.close()
            copied.close()
        _fsync_file(staged)
        os.link(staged,target)
    return target


def _fsync_file(path: Path) -> None:
    """Flush a file's contents and metadata as far as the platform allows."""

    # Windows rejects fsync on a read-only descriptor; use a read/write
    # descriptor without changing the file contents.
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())


def atomic_json_write(path: Path, payload: Any, *, backup: bool = True) -> None:
    """Durably replace *path* with JSON, preserving a valid ``.bak`` copy.

    The backup is written before the live file is replaced.  If power is lost
    during replacement, the next process start can recover from either the
    complete live file, a complete temporary file, or the last backup.
    """

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    backup_path = target.with_suffix(target.suffix + ".bak")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())

    if backup and target.exists():
        backup_tmp = backup_path.with_suffix(backup_path.suffix + ".tmp")
        shutil.copyfile(target, backup_tmp)
        _fsync_file(backup_tmp)
        backup_tmp.replace(backup_path)
    temporary.replace(target)
    _fsync_file(target)


def load_json_recover(path: Path, default: Any) -> Any:
    """Load the newest valid JSON snapshot among target/tmp/backup.

    A valid but older target must not win over a newer fsynced temporary file
    left by a crash between write and replace.  ``updated_at`` is preferred;
    filesystem mtime is the fallback for legacy snapshots.
    """

    target = Path(path)
    candidates = [
        target,
        target.with_suffix(target.suffix + ".tmp"),
        target.with_suffix(target.suffix + ".bak"),
    ]
    valid: list[tuple[datetime, Any]] = []
    for candidate in candidates:
        try:
            with candidate.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            updated = None
            if isinstance(payload, dict) and payload.get("updated_at"):
                try:
                    updated = datetime.fromisoformat(str(payload["updated_at"]).replace("Z", "+00:00"))
                    if updated.tzinfo is None:
                        updated = updated.replace(tzinfo=timezone.utc)
                except (TypeError, ValueError):
                    updated = None
            if updated is None:
                updated = datetime.fromtimestamp(candidate.stat().st_mtime, timezone.utc)
            valid.append((updated, payload))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError):
            continue
    if not valid:
        return default
    valid.sort(key=lambda item: item[0])
    return valid[-1][1]
