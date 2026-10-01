"""Best-effort local wake hints for the exact-three reference runtime.

The collector and worker share a small, local UNIX datagram.  A datagram is
only a latency hint: the worker still reads the durable market store and the
normal source-completion/cycle gates remain authoritative.  This module keeps
the transport deliberately independent from RuntimeStore and SQLite so a
broken peer, malformed packet, or full socket can never make ingestion or
evaluation unsafe.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
from typing import Any, Callable, Deque, Mapping, TypedDict


WAKE_SCHEMA = "reference_wake_v1"
DEFAULT_SOCKET_NAME = "reference-wake.sock"
MAX_WAKE_BYTES = 4096
MAX_SOCKET_PATH_BYTES = 107  # sockaddr_un.sun_path leaves one byte for NUL.
MAX_PENDING_HINTS = 128
MAX_SEEN_KEYS = 512
WAKE_SYMBOLS = frozenset(("BTCUSDT", "ETHUSDT", "SOLUSDT"))
# Internal ownership probe. It is ignored by listeners before envelope
# validation so probing an active endpoint never becomes an invalid wake.
_PROBE_PACKET = b'{"schema":"reference_wake_probe_v1"}'
_SOCKET_ENV_NAMES = (
    "REFERENCE_WAKE_SOCKET",
    "REFERENCE_WAKE_SOCKET_PATH",
    "REFERENCE_WAKE_PATH",
    "TRADEBOT_REFERENCE_WAKE_SOCK",
    "TRADEBOT_REFERENCE_WAKE_SOCKET",
    "TRADEBOT_REFERENCE_WAKE_PATH",
)


class WakePathError(ValueError):
    """Raised internally when a configured socket path is unsafe."""


class WakeHint(TypedDict):
    schema: str
    symbol: str
    bar_open: str
    bar_close: str
    source_received_at: str
    sent_at: str
    stable_key: str
    payload_hash: str


class WakeTelemetry:
    """Bounded, in-memory transport counters and receipt/processing samples."""

    def __init__(self, *, max_samples: int = 128):
        self.sent = 0
        self.received = 0
        self.processed = 0
        self.dropped = 0
        self.invalid = 0
        self.duplicates = 0
        self._samples: Deque[dict[str, Any]] = deque(maxlen=max(1, int(max_samples)))

    def _add(
        self,
        kind: str,
        hint: Mapping[str, Any] | None,
        *,
        at: str | None = None,
        received_at: str | None = None,
    ) -> None:
        try:
            stable_key = hint.get("stable_key") if isinstance(hint, Mapping) else None
            source_received_at = hint.get("source_received_at") if isinstance(hint, Mapping) else None
        except Exception:
            # Telemetry is diagnostic-only; an unusual caller mapping must
            # never turn a best-effort send/drop path into a runtime failure.
            stable_key = source_received_at = None
        row = {
            "kind": kind,
            "stable_key": stable_key,
            "source_received_at": source_received_at,
            "received_at": received_at if received_at is not None else at if kind == "received" else None,
            "processed_at": at if kind == "processed" else None,
        }
        self._samples.append(row)

    def record_sent(self, hint: Mapping[str, Any]) -> None:
        self.sent += 1
        self._add("sent", hint, at=str(hint.get("sent_at") or ""))

    def record_received(self, hint: Mapping[str, Any], *, at: str) -> None:
        self.received += 1
        self._add("received", hint, at=at)

    def record_processed(self, hint: Mapping[str, Any], *, at: str, received_at: str | None = None) -> None:
        self.processed += 1
        self._add("processed", hint, at=at, received_at=received_at)

    def record_dropped(self, hint: Mapping[str, Any] | None = None) -> None:
        self.dropped += 1
        self._add("dropped", hint)

    def record_invalid(self, hint: Mapping[str, Any] | None = None) -> None:
        self.invalid += 1
        self._add("invalid", hint)

    def record_duplicate(self, hint: Mapping[str, Any]) -> None:
        self.duplicates += 1
        self.dropped += 1
        self._add("duplicate", hint)

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-safe bounded view suitable for status diagnostics."""
        return {
            "sent": self.sent,
            "received": self.received,
            "processed": self.processed,
            "dropped": self.dropped,
            "invalid": self.invalid,
            "duplicates": self.duplicates,
            "samples": list(self._samples),
        }

    as_dict = snapshot

    def __getitem__(self, key: str) -> Any:
        return self.snapshot()[key]


def _state_root(state_dir: str | os.PathLike[str]) -> Path:
    root = Path(state_dir).expanduser().resolve(strict=False)
    if root == root.parent:
        raise WakePathError("wake state directory must not be filesystem root")
    return root


def _resolve_wake_socket_path(
    state_dir: str | os.PathLike[str], configured: str | os.PathLike[str] | None = None
) -> Path:
    """Resolve a socket path constrained to the shared runtime state tree.

    An explicit relative path is interpreted below ``state_dir``.  Absolute
    values are accepted only when they resolve below that same directory.  A
    path outside the state tree, a path that is too long for ``sockaddr_un``,
    or a path naming the state directory itself is rejected before any unlink
    or bind operation occurs.
    """
    root = _state_root(state_dir)
    value: str | os.PathLike[str] | None = configured
    if value is None or not str(value).strip():
        for name in _SOCKET_ENV_NAMES:
            candidate = os.environ.get(name)
            if candidate and candidate.strip():
                value = candidate
                break
    candidate = Path(value) if value is not None and str(value).strip() else root / DEFAULT_SOCKET_NAME
    if not candidate.is_absolute():
        candidate = root / candidate
    # Keep the lexical path so a listener can reject an existing symlink
    # rather than silently following it.  Resolve a second copy only for the
    # containment check below.
    candidate = Path(os.path.abspath(os.fspath(candidate.expanduser())))
    resolved = candidate.resolve(strict=False)
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise WakePathError("wake socket path outside shared state directory") from exc
    if not relative.parts or resolved == root:
        raise WakePathError("wake socket path must be a file below shared state directory")
    encoded = os.fsencode(str(candidate))
    if hasattr(socket, "AF_UNIX") and len(encoded) > MAX_SOCKET_PATH_BYTES:
        raise WakePathError("wake socket path exceeds UNIX sockaddr limit")
    return candidate


def resolve_wake_socket_path(
    state_dir: str | os.PathLike[str], configured: str | os.PathLike[str] | None = None
) -> Path:
    """Resolve a path, converting malformed operator input to one safe error."""
    try:
        return _resolve_wake_socket_path(state_dir, configured)
    except WakePathError:
        raise
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise WakePathError("wake socket path invalid") from exc


# A shorter alias is useful to callers that do not need the implementation
# detail in the name, while keeping the explicit function above discoverable.
resolve_wake_path = resolve_wake_socket_path


def _parse_timestamp(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value or len(value) > 80:
        raise ValueError(f"wake {field} invalid")
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        raise ValueError(f"wake {field} invalid") from None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"wake {field} timezone required")
    return parsed.astimezone(timezone.utc)


def _canonical_key(symbol: str, bar_open: str, bar_close: str) -> str:
    return f"candle_1h:{symbol}:{bar_open}:{bar_close}"


def _payload_hash(stable_key: str) -> str:
    return hashlib.sha256(stable_key.encode("utf-8")).hexdigest()


def build_wake_hint(
    symbol: str,
    bar_open: str,
    bar_close: str,
    source_received_at: str,
    *,
    sent_at: str | None = None,
) -> dict[str, str]:
    """Build the small secret-free wire payload for a durable 1H candle."""
    if symbol not in WAKE_SYMBOLS:
        raise ValueError("wake symbol invalid")
    opened = _parse_timestamp(bar_open, "bar_open")
    closed = _parse_timestamp(bar_close, "bar_close")
    received = _parse_timestamp(source_received_at, "source_received_at")
    if closed - opened != timedelta(hours=1):
        raise ValueError("wake bar interval invalid")
    emitted = _parse_timestamp(sent_at, "sent_at") if sent_at is not None else datetime.now(timezone.utc)
    stable_key = _canonical_key(symbol, opened.isoformat(), closed.isoformat())
    return {
        "schema": WAKE_SCHEMA,
        "symbol": symbol,
        "bar_open": opened.isoformat(),
        "bar_close": closed.isoformat(),
        "source_received_at": received.isoformat(),
        "sent_at": emitted.isoformat(),
        "stable_key": stable_key,
        "payload_hash": _payload_hash(stable_key),
    }


def validate_wake_hint(value: Any) -> dict[str, str]:
    """Validate and normalize one untrusted datagram without exposing it."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        if len(value) > MAX_WAKE_BYTES:
            raise ValueError("wake packet too large")
        try:
            value = bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("wake packet encoding invalid") from None
    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_WAKE_BYTES:
            raise ValueError("wake packet too large")
        try:
            value = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError, RecursionError):
            raise ValueError("wake packet JSON invalid") from None
    if not isinstance(value, Mapping):
        raise ValueError("wake packet object required")
    required = {
        "schema",
        "symbol",
        "bar_open",
        "bar_close",
        "source_received_at",
        "sent_at",
    }
    fields = set(value)
    identity_fields = fields - required
    if not required.issubset(fields) or not identity_fields.issubset({"stable_key", "payload_hash"}) or not identity_fields:
        raise ValueError("wake packet fields invalid")
    # Rebuild through the canonical constructor. This both validates all
    # timestamps and prevents unknown data from crossing the transport.
    if value.get("schema") != WAKE_SCHEMA:
        raise ValueError("wake schema invalid")
    hint = build_wake_hint(
        value.get("symbol"),
        value.get("bar_open"),
        value.get("bar_close"),
        value.get("source_received_at"),
        sent_at=value.get("sent_at"),
    )
    if ("stable_key" in value and value.get("stable_key") != hint["stable_key"]) or (
        "payload_hash" in value and value.get("payload_hash") != hint["payload_hash"]
    ):
        raise ValueError("wake identity invalid")
    return hint


parse_wake_hint = validate_wake_hint


def encode_wake_hint(hint: Mapping[str, Any]) -> bytes:
    normalized = validate_wake_hint(hint)
    raw = json.dumps(normalized, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    if len(raw) > MAX_WAKE_BYTES:
        raise ValueError("wake packet too large")
    return raw


class ReferenceWakeEmitter:
    """Best-effort datagram sender used after a market-store commit."""

    def __init__(self, socket_path: str | os.PathLike[str] | None, telemetry: WakeTelemetry | None = None):
        self.socket_path = Path(socket_path) if socket_path is not None else None
        self.telemetry = telemetry or WakeTelemetry()

    def emit(self, hint: Mapping[str, Any] | None = None, **fields: Any) -> bool:
        """Send one hint, returning false for every transport/validation error."""
        try:
            candidate = dict(hint or {})
            candidate.update(fields)
            raw = encode_wake_hint(candidate)
        except (TypeError, ValueError, OverflowError, RecursionError):
            self.telemetry.record_invalid(hint if isinstance(hint, Mapping) else None)
            self.telemetry.record_dropped(hint if isinstance(hint, Mapping) else None)
            return False
        if self.socket_path is None:
            self.telemetry.record_dropped(candidate)
            return False
        if not hasattr(socket, "AF_UNIX"):
            # Windows builds without AF_UNIX and restricted runtimes without
            # the address family simply use the worker's one-second fallback.
            self.telemetry.record_dropped(candidate)
            return False
        try:
            existing = self.socket_path.lstat()
            if stat.S_ISLNK(existing.st_mode) or not stat.S_ISSOCK(existing.st_mode):
                self.telemetry.record_dropped(candidate)
                return False
        except FileNotFoundError:
            # The worker may not have started yet; sendto() below will fail
            # closed and increment the drop counter without blocking the
            # collector.
            pass
        except OSError:
            self.telemetry.record_dropped(candidate)
            return False
        try:
            sender = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            try:
                sender.setblocking(False)
                sender.sendto(raw, os.fsencode(str(self.socket_path)))
            finally:
                sender.close()
        except (AttributeError, OSError, ValueError):
            self.telemetry.record_dropped(candidate)
            return False
        self.telemetry.record_sent(candidate)
        return True

    def send(self, hint: Mapping[str, Any] | None = None, **fields: Any) -> bool:
        return self.emit(hint, **fields)

    def send_hint(self, hint: Mapping[str, Any] | None = None, **fields: Any) -> bool:
        return self.emit(hint, **fields)

    def emit_candle(
        self, symbol: str, bar_open: str, bar_close: str, source_received_at: str, *, sent_at: str | None = None
    ) -> bool:
        try:
            hint = build_wake_hint(symbol, bar_open, bar_close, source_received_at, sent_at=sent_at)
        except (TypeError, ValueError, OverflowError, RecursionError):
            self.telemetry.record_invalid()
            self.telemetry.record_dropped()
            return False
        return self.emit(hint)


WakeEmitter = ReferenceWakeEmitter


def _safe_unlink_socket(path: Path, *, expected: tuple[int, int] | None = None) -> bool:
    """Remove only an actual socket inode, never a symlink or regular file."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISSOCK(info.st_mode):
        return False
    if expected is not None and (info.st_dev, info.st_ino) != expected:
        return False
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    except OSError:
        return False
    return True


def _probe_existing_socket(path: Path) -> bool | None:
    """Return True for active/unsafe, False for stale, None for absent.

    Unix datagram sockets do not expose a portable listener query.  A small
    internal probe lets us distinguish a live peer from a pathname left by a
    crashed process.  Unknown/permission errors are treated as active so a
    startup failure can never remove another process' endpoint.
    """
    if not hasattr(socket, "AF_UNIX"):
        return True
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        probe.settimeout(0.2)
        try:
            probe.connect(os.fsencode(str(path)))
            probe.send(_PROBE_PACKET)
            return True
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno in {errno.ENOENT, errno.ECONNREFUSED, errno.ENOTCONN}:
                return False
            return True
    finally:
        probe.close()


class ReferenceWakeListener:
    """Asynchronous datagram receiver that only invokes a hint callback."""

    def __init__(
        self,
        socket_path: str | os.PathLike[str] | None,
        *,
        on_hint: Callable[[dict[str, str]], None] | None = None,
        telemetry: WakeTelemetry | None = None,
        max_pending: int = MAX_PENDING_HINTS,
    ):
        self.socket_path = Path(socket_path) if socket_path is not None else None
        self.on_hint = on_hint
        self.telemetry = telemetry or WakeTelemetry()
        self.max_pending = max(1, int(max_pending))
        self._socket: socket.socket | None = None
        self._socket_identity: tuple[int, int] | None = None
        self._stopping = False
        self._seen: dict[str, None] = {}
        self._pending: Deque[dict[str, str]] = deque(maxlen=self.max_pending)
        self.wake_event: Any = None

    @property
    def socket(self) -> socket.socket | None:
        return self._socket

    @property
    def pending(self) -> tuple[dict[str, str], ...]:
        return tuple(self._pending)

    def start(self) -> bool:
        """Bind the listener, cleaning only a stale socket we can identify."""
        if self._socket is not None:
            return True
        if self.socket_path is None:
            self.telemetry.record_dropped()
            return False
        if not hasattr(socket, "AF_UNIX"):
            self.telemetry.record_dropped()
            return False
        path = self.socket_path
        try:
            # Do not follow or delete a symlink/regular file.  A caller that
            # supplied an unsafe path gets the fallback tick only.
            if path.exists() or path.is_symlink():
                try:
                    info = path.lstat()
                except OSError:
                    self.telemetry.record_dropped()
                    return False
                if stat.S_ISLNK(info.st_mode) or not stat.S_ISSOCK(info.st_mode):
                    self.telemetry.record_dropped()
                    return False
                identity = (info.st_dev, info.st_ino)
                # Never unlink before checking ownership: a second worker may
                # already be serving this endpoint.  Only a refused probe
                # proves that the old inode is stale.
                if _probe_existing_socket(path) is not False:
                    self.telemetry.record_dropped()
                    return False
                try:
                    current = path.lstat()
                except FileNotFoundError:
                    current = None
                if current is not None and (current.st_dev, current.st_ino) != identity:
                    self.telemetry.record_dropped()
                    return False
                if current is not None and not _safe_unlink_socket(path, expected=identity):
                    self.telemetry.record_dropped()
                    return False
            path.parent.mkdir(parents=True, exist_ok=True)
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            listener.setblocking(False)
            listener.bind(os.fsencode(str(path)))
            info = path.lstat()
            self._socket = listener
            self._socket_identity = (info.st_dev, info.st_ino)
            self._stopping = False
            try:
                import asyncio

                self.wake_event = asyncio.Event()
            except Exception:
                self.wake_event = None
            return True
        except (AttributeError, OSError, ValueError):
            try:
                if "listener" in locals():
                    listener.close()
            except OSError:
                pass
            self.telemetry.record_dropped()
            return False

    async def run(self) -> None:
        """Receive/validate hints until cancelled or stopped."""
        import asyncio

        listener = self._socket
        if listener is None:
            return
        try:
            while not self._stopping:
                try:
                    raw = await asyncio.get_running_loop().sock_recv(listener, MAX_WAKE_BYTES + 1)
                except (OSError, asyncio.CancelledError):
                    if self._stopping:
                        return
                    raise
                # Ownership probes are local control traffic, not malformed
                # wake envelopes and must not affect health counters.
                if raw == _PROBE_PACKET:
                    continue
                try:
                    hint = validate_wake_hint(raw)
                except (TypeError, ValueError, OverflowError, RecursionError):
                    self.telemetry.record_invalid()
                    self.telemetry.record_dropped()
                    continue
                self.telemetry.record_received(hint, at=datetime.now(timezone.utc).isoformat())
                key = hint["stable_key"]
                if key in self._seen:
                    self.telemetry.record_duplicate(hint)
                    continue
                self._seen[key] = None
                if len(self._seen) > MAX_SEEN_KEYS:
                    self._seen.pop(next(iter(self._seen)))
                try:
                    if self.on_hint is not None:
                        self.on_hint(hint)
                except Exception:
                    # A callback is a wake signal only.  It must not kill the
                    # receiver or alter the collector/worker safety boundary.
                    self.telemetry.record_dropped(hint)
                    continue
                # A callback-backed listener hands the hint to the worker
                # immediately; retaining another copy would only consume the
                # bounded queue for the lifetime of a long-running process.
                # Standalone listeners keep a bounded queue for callers that
                # choose to drain() rather than install a callback.
                if self.on_hint is None:
                    if len(self._pending) >= self.max_pending:
                        self.telemetry.record_dropped(hint)
                        continue
                    self._pending.append(hint)
                if self.wake_event is not None:
                    self.wake_event.set()
        except asyncio.CancelledError:
            raise
        except OSError:
            if not self._stopping:
                self.telemetry.record_dropped()

    def drain(self) -> list[dict[str, str]]:
        values = list(self._pending)
        self._pending.clear()
        return values

    async def stop(self) -> None:
        self._stopping = True
        listener, self._socket = self._socket, None
        if listener is not None:
            try:
                listener.close()
            except OSError:
                pass
        # A failed start never owns the pathname.  For a running listener,
        # retain the inode captured after bind so a replacement endpoint can
        # never be deleted by this instance.
        owned_identity = self._socket_identity if listener is not None else None
        if self.socket_path is not None and owned_identity is not None:
            _safe_unlink_socket(self.socket_path, expected=owned_identity)
        self._socket_identity = None
        if self.wake_event is not None:
            self.wake_event.set()

    close = stop


WakeListener = ReferenceWakeListener


__all__ = [
    "DEFAULT_SOCKET_NAME",
    "MAX_WAKE_BYTES",
    "ReferenceWakeEmitter",
    "ReferenceWakeListener",
    "WakeEmitter",
    "WakeListener",
    "WakePathError",
    "WakeHint",
    "WakeTelemetry",
    "WAKE_SCHEMA",
    "build_wake_hint",
    "encode_wake_hint",
    "parse_wake_hint",
    "resolve_wake_path",
    "resolve_wake_socket_path",
    "validate_wake_hint",
]
