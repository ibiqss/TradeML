# -*- coding: utf-8 -*-
"""Append-only, content-addressed storage for historical dataset versions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import errno
from typing import Any
from uuid import uuid4

if os.name == "nt":
    import msvcrt
else:  # pragma: no cover - selected by platform
    import fcntl


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_METADATA_FIELDS = {
    "sha256",
    "symbol",
    "timeframe",
    "format",
    "row_count",
    "min_bar_open",
    "max_bar_open",
    "parent_hash",
    "created_at",
}


class SnapshotConflictError(RuntimeError):
    """An existing content-addressed path disagrees with its expected content."""


class SnapshotTransactionInProgressError(RuntimeError):
    """A multi-format snapshot publication did not finish cleanly."""


@dataclass(frozen=True)
class SnapshotArtifact:
    sha256: str
    content_path: Path
    metadata_path: Path
    metadata: dict[str, Any]


_LOCAL_LOCKS: dict[str, threading.Lock] = {}
_LOCAL_LOCKS_GUARD = threading.Lock()


def _snapshot_stem(canonical_path: str | Path) -> str:
    return Path(canonical_path).stem


def snapshot_lock_path(canonical_path: str | Path) -> Path:
    path = Path(canonical_path)
    return path.parent / ".locks" / f"{_snapshot_stem(path)}.lock"


def snapshot_transaction_marker_path(canonical_path: str | Path) -> Path:
    path = Path(canonical_path)
    return path.parent / f".{_snapshot_stem(path)}.transaction.json"


def assert_snapshot_transaction_clear(canonical_path: str | Path) -> None:
    marker = snapshot_transaction_marker_path(canonical_path)
    if marker.exists():
        raise SnapshotTransactionInProgressError(
            f"historical snapshot publication is incomplete; refusing to read canonical data "
            f"while transaction marker exists: {marker}"
        )


@contextmanager
def snapshot_writer_lock(canonical_path: str | Path):
    """Serialize all writers for one symbol/timeframe across threads and processes."""
    lock_path = snapshot_lock_path(canonical_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    key = str(lock_path.resolve())
    with _LOCAL_LOCKS_GUARD:
        local_lock = _LOCAL_LOCKS.setdefault(key, threading.Lock())
    local_lock.acquire()
    stream = None
    os_lock_acquired = False
    try:
        stream = lock_path.open("a+b")
        if os.name == "nt":
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
                os.fsync(stream.fileno())
            stream.seek(0)
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    os_lock_acquired = True
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLOCK}:
                        raise
                    time.sleep(0.05)
        else:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            os_lock_acquired = True
        yield
    finally:
        try:
            if stream is not None and os_lock_acquired:
                if os.name == "nt":
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        finally:
            try:
                if stream is not None:
                    stream.close()
            finally:
                local_lock.release()


def _windows_move_file(source: Path, destination: Path, flags: int) -> None:
    import ctypes
    from ctypes import wintypes

    move_file_ex = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
    move_file_ex.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
    move_file_ex.restype = wintypes.BOOL
    if not move_file_ex(str(source), str(destination), flags):
        raise ctypes.WinError(ctypes.get_last_error())


def durable_replace(source: str | Path, destination: str | Path) -> None:
    source_path = Path(source)
    destination_path = Path(destination)
    if os.name == "nt":
        # MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH
        _windows_move_file(source_path, destination_path, 0x00000001 | 0x00000008)
    else:
        os.replace(source_path, destination_path)
        _fsync_directory(destination_path.parent)


def _durable_remove(path: Path) -> None:
    if os.name == "nt":
        tombstone = path.with_name(f".{path.name}.{uuid4().hex}.cleared")
        # Persist removal of the marker name as a same-volume rename. A
        # leftover tombstone is inert if cleanup is interrupted.
        _windows_move_file(path, tombstone, 0x00000008)  # MOVEFILE_WRITE_THROUGH
        try:
            tombstone.unlink()
        except OSError:
            pass
    else:
        path.unlink()
        _fsync_directory(path.parent)


def write_snapshot_transaction_marker(canonical_path: str | Path, payload: dict[str, Any]) -> Path:
    """Durably publish a marker before any canonical file in a transaction changes."""
    marker = snapshot_transaction_marker_path(canonical_path)
    marker.parent.mkdir(parents=True, exist_ok=True)
    if marker.exists():
        raise SnapshotTransactionInProgressError(
            f"refusing to start publication while transaction marker exists: {marker}"
        )
    encoded = (json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{marker.name}.", suffix=".tmp", dir=marker.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if os.name == "nt":
            try:
                _windows_move_file(temp_path, marker, 0x00000008)  # MOVEFILE_WRITE_THROUGH
            except OSError as exc:
                if getattr(exc, "winerror", None) in {80, 183}:
                    raise SnapshotTransactionInProgressError(
                        f"refusing to replace existing transaction marker: {marker}"
                    ) from exc
                raise
        else:
            try:
                os.link(temp_path, marker)
            except FileExistsError as exc:
                raise SnapshotTransactionInProgressError(
                    f"refusing to replace existing transaction marker: {marker}"
                ) from exc
            _fsync_directory(marker.parent)
        return marker
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def clear_snapshot_transaction_marker(canonical_path: str | Path) -> None:
    marker = snapshot_transaction_marker_path(canonical_path)
    if marker.exists():
        _durable_remove(marker)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _created_at() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _fsync_directory(directory: Path) -> None:
    # Windows does not expose a portable directory fsync through os.open.
    if os.name == "nt":
        return
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_create(path: Path, payload: bytes) -> bool:
    """Publish bytes without replacing an existing path; return whether created."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            # A hard link makes publication atomic and fails if the target exists.
            os.link(temp_path, path)
            _fsync_directory(path.parent)
            return True
        except FileExistsError:
            return False
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def _snapshot_paths(
    historical_dir: Path,
    symbol: str,
    timeframe: str,
    file_format: str,
    digest: str,
) -> tuple[Path, Path]:
    folder = historical_dir / ".snapshots" / symbol / timeframe / file_format
    return folder / f"{digest}.{file_format}", folder / f"{digest}.json"


def _validate_identity(metadata: dict[str, Any], expected: dict[str, Any]) -> None:
    if set(metadata) != _METADATA_FIELDS:
        raise SnapshotConflictError("snapshot metadata has an unexpected schema")
    for field in ("sha256", "symbol", "timeframe", "format", "row_count", "min_bar_open", "max_bar_open"):
        if metadata.get(field) != expected.get(field):
            raise SnapshotConflictError(f"snapshot metadata conflict in {field}")
    parent_hash = metadata.get("parent_hash")
    if parent_hash is not None and not (isinstance(parent_hash, str) and _SHA256_RE.fullmatch(parent_hash)):
        raise SnapshotConflictError("snapshot metadata has an invalid parent_hash")
    if not isinstance(metadata.get("created_at"), str) or not metadata["created_at"]:
        raise SnapshotConflictError("snapshot metadata has an invalid created_at")


def _read_metadata(path: Path, expected: dict[str, Any]) -> dict[str, Any] | None:
    if not path.exists():
        return None
    if path.is_symlink():
        raise SnapshotConflictError(f"snapshot metadata path is a symlink: {path}")
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SnapshotConflictError(f"cannot read existing snapshot metadata: {path}") from exc
    if not isinstance(metadata, dict):
        raise SnapshotConflictError(f"snapshot metadata is not an object: {path}")
    _validate_identity(metadata, expected)
    return metadata


def archive_snapshot(
    historical_dir: str | Path,
    payload: bytes,
    *,
    symbol: str,
    timeframe: str,
    file_format: str,
    row_count: int,
    min_bar_open: str | None,
    max_bar_open: str | None,
    parent_hash: str | None,
    created_at: str | None = None,
) -> SnapshotArtifact:
    """Archive exact dataset bytes and immutable metadata without overwriting.

    A repeated archive of the same dataset identity is idempotent. Its first
    metadata, including parent hash and creation time, remains authoritative.
    """
    root = Path(historical_dir)
    normalized_symbol = str(symbol).strip().upper()
    normalized_timeframe = str(timeframe).strip().lower()
    normalized_format = str(file_format).strip().lower()
    if not re.fullmatch(r"[A-Z0-9_-]+", normalized_symbol):
        raise ValueError(f"invalid snapshot symbol: {symbol!r}")
    if not re.fullmatch(r"[0-9]+[a-z]+", normalized_timeframe):
        raise ValueError(f"invalid snapshot timeframe: {timeframe!r}")
    if normalized_format not in {"csv", "parquet"}:
        raise ValueError(f"invalid snapshot format: {file_format!r}")
    if isinstance(row_count, bool) or int(row_count) < 0:
        raise ValueError("row_count must be a non-negative integer")
    if parent_hash is not None and not (isinstance(parent_hash, str) and _SHA256_RE.fullmatch(parent_hash)):
        raise ValueError("parent_hash must be a lowercase SHA-256 digest or None")
    if min_bar_open is not None and not isinstance(min_bar_open, str):
        raise ValueError("min_bar_open must be a string or None")
    if max_bar_open is not None and not isinstance(max_bar_open, str):
        raise ValueError("max_bar_open must be a string or None")

    digest = sha256_bytes(payload)
    content_path, metadata_path = _snapshot_paths(
        root, normalized_symbol, normalized_timeframe, normalized_format, digest
    )
    expected = {
        "sha256": digest,
        "symbol": normalized_symbol,
        "timeframe": normalized_timeframe,
        "format": normalized_format,
        "row_count": int(row_count),
        "min_bar_open": min_bar_open,
        "max_bar_open": max_bar_open,
    }

    existing_metadata = _read_metadata(metadata_path, expected)
    if content_path.is_symlink():
        raise SnapshotConflictError(f"snapshot content path is a symlink: {content_path}")
    created = _atomic_create(content_path, payload)
    if not created and content_path.read_bytes() != payload:
        raise SnapshotConflictError(f"existing snapshot bytes conflict with SHA-256 path: {content_path}")

    if existing_metadata is None:
        metadata = {
            **expected,
            "parent_hash": parent_hash,
            "created_at": created_at or _created_at(),
        }
        metadata_bytes = (json.dumps(metadata, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        manifest_created = _atomic_create(metadata_path, metadata_bytes)
        if not manifest_created:
            existing_metadata = _read_metadata(metadata_path, expected)
            if existing_metadata is None:
                raise SnapshotConflictError(f"snapshot metadata publication failed: {metadata_path}")
            metadata = existing_metadata
    else:
        metadata = existing_metadata

    return SnapshotArtifact(
        sha256=digest,
        content_path=content_path,
        metadata_path=metadata_path,
        metadata=dict(metadata),
    )
