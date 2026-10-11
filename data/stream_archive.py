# -*- coding: utf-8 -*-
"""Small JSONL archive for live market-context stream events."""

from __future__ import annotations

import json
import hashlib
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


class StreamArchiveWriter:
    """Append selected raw payloads and compact closed bars to daily JSONL.

    The writer is intentionally tiny: live code can call it opportunistically,
    and archive failures should stay isolated from order/execution logic.
    """

    def __init__(
        self,
        root: str | Path = "data/stream_archive",
        *,
        retention_days: int = 30,
        retention_days_by_stream: dict[str, int] | None = None,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.retention_days = max(1, int(retention_days))
        self.retention_days_by_stream = {
            str(key): max(1, int(value))
            for key, value in (retention_days_by_stream or {}).items()
        }
        # None = never pruned. (0.0 skipped the first prune for an hour after boot on Windows,
        # where time.monotonic() is the system uptime.)
        self._last_prune: float | None = None
        self._write_counts: dict[str, int] = defaultdict(int)
        self._last_write_at: dict[str, str] = {}
        self._last_path: dict[str, str] = {}
        self._write_failures = 0
        self._last_error: str | None = None
        self._unique_event_ids: dict[Path, set[str]] = {}
        self._unique_file_sizes: dict[Path, int] = {}
        self._unique_loaded_paths: set[Path] = set()

    @staticmethod
    def _event_time(payload: dict[str, Any]) -> datetime:
        for key in ("E", "T", "bar_timestamp", "candle_time"):
            raw = payload.get(key)
            if raw is None:
                continue
            try:
                if isinstance(raw, (int, float)) or str(raw).strip().isdigit():
                    return datetime.fromtimestamp(float(raw) / 1000.0, tz=timezone.utc)
                parsed = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
                return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError, OSError, OverflowError):
                pass
        return datetime.now(timezone.utc)

    @staticmethod
    def _safe_symbol(payload: dict[str, Any]) -> str | None:
        raw = payload.get("symbol") or payload.get("s")
        order = payload.get("o")
        if raw is None and isinstance(order, dict):
            raw = order.get("s")
        if raw is None:
            return None
        value = str(raw).upper().replace("/", "").replace(":", "").replace("-", "")
        return value or None

    @staticmethod
    def _event_id(stream: str, payload: dict[str, Any]) -> str:
        if stream == "forceOrder":
            # The symbol-specific worker and the all-market collector expose
            # the same order with different wrapper fields (`ps`/`st`).
            # Hash the stable order payload so those two observers converge on
            # one durable event id.
            order = payload.get("o") if isinstance(payload.get("o"), dict) else payload
            payload = {
                "event": payload.get("e", "forceOrder"),
                "event_time": payload.get("E"),
                "order": {
                    key: order.get(key)
                    for key in ("s", "S", "o", "f", "q", "p", "ap", "X", "l", "z", "T")
                    if key in order
                },
            }
        canonical = json.dumps(
            {"stream": stream, "payload": payload},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def _path_for(self, stream_name: str, payload: dict[str, Any]) -> tuple[str, datetime, Path]:
        """Return the canonical stream/path tuple without writing anything."""

        event_time = self._event_time(payload)
        stream = str(stream_name).strip() or "unknown"
        relative_root = self.root / stream
        if stream in {"aggTrade", "forceOrder"}:
            symbol = self._safe_symbol(payload)
            if symbol:
                relative_root = relative_root / symbol
        return stream, event_time, relative_root / f"{event_time:%Y-%m-%d}.jsonl"

    @staticmethod
    def _lock_file(handle: Any) -> Any:
        """Best-effort cross-process lock for the Linux shadow host.

        Windows/local tests do not expose ``fcntl``; the append remains safe
        within one process there.  The production Oracle host is Linux, where
        the advisory lock prevents the two shadow workers and the standalone
        collector from writing the same force-order record twice.
        """

        try:
            import fcntl  # type: ignore

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            return fcntl
        except (ImportError, OSError):
            return None

    @staticmethod
    def _unlock_file(handle: Any, fcntl_module: Any) -> None:
        if fcntl_module is not None:
            try:
                fcntl_module.flock(handle.fileno(), fcntl_module.LOCK_UN)
            except OSError:
                pass

    def append(self, stream_name: str, payload: dict[str, Any], *, durable: bool = False) -> Path:
        stream, _event_time, path = self._path_for(stream_name, payload)
        record = {
            "event_id": self._event_id(stream, payload),
            "archived_at": datetime.now(timezone.utc).isoformat(),
            "stream": stream,
            "payload": payload,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True, default=str))
                handle.write("\n")
                if durable:
                    handle.flush()
                    os.fsync(handle.fileno())
        except Exception as exc:
            self._write_failures += 1
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise
        self._write_counts[stream] += 1
        self._last_write_at[stream] = datetime.now(timezone.utc).isoformat()
        self._last_path[stream] = str(path)
        if stream == "forceOrder":
            self._unique_loaded_paths.discard(path)
            self._unique_file_sizes.pop(path, None)
        self._maybe_prune()
        return path

    def append_unique(
        self, stream_name: str, payload: dict[str, Any], *, durable: bool = False
    ) -> Path:
        """Append an event only once, including across process restarts.

        The force-order feed can be observed by both shadow workers and the
        dedicated collector.  Their deterministic event id is checked while
        holding an OS file lock, so a restart or two simultaneous writers
        cannot inflate liquidation counts.
        """

        stream, _event_time, path = self._path_for(stream_name, payload)
        event_id = self._event_id(stream, payload)
        record = {
            "event_id": event_id,
            "archived_at": datetime.now(timezone.utc).isoformat(),
            "stream": stream,
            "payload": payload,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a+", encoding="utf-8") as handle:
                lock_module = self._lock_file(handle)
                try:
                    # Refresh the in-process cache only when another writer
                    # changed the file.  This keeps high-volume days linear
                    # while still seeing a concurrent collector append after
                    # the file lock is acquired.
                    current_size = os.fstat(handle.fileno()).st_size
                    known_size = self._unique_file_sizes.get(path)
                    needs_scan = path not in self._unique_loaded_paths or known_size != current_size
                    seen = self._unique_event_ids.setdefault(path, set())
                    if needs_scan:
                        seen.clear()
                        handle.seek(0)
                        for line in handle:
                            try:
                                existing = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(existing, dict) and existing.get("event_id"):
                                seen.add(str(existing["event_id"]))
                        self._unique_loaded_paths.add(path)
                        self._unique_file_sizes[path] = current_size
                    if event_id in seen:
                        return path
                    handle.seek(0, os.SEEK_END)
                    handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True, default=str))
                    handle.write("\n")
                    if durable:
                        handle.flush()
                        os.fsync(handle.fileno())
                    seen.add(event_id)
                    self._unique_file_sizes[path] = os.fstat(handle.fileno()).st_size
                finally:
                    self._unlock_file(handle, lock_module)
        except Exception as exc:
            self._write_failures += 1
            self._last_error = f"{type(exc).__name__}: {exc}"
            raise
        self._write_counts[stream] += 1
        self._last_write_at[stream] = datetime.now(timezone.utc).isoformat()
        self._last_path[stream] = str(path)
        self._maybe_prune()
        return path

    def _maybe_prune(self) -> None:
        """Bound raw stream retention; SQLite/candle snapshots remain intact."""

        now = time.monotonic()
        if self._last_prune is not None and now - self._last_prune < 3600:
            return
        self._last_prune = now
        for path in self.root.rglob("*.jsonl"):
            try:
                relative = path.relative_to(self.root)
                stream = relative.parts[0] if relative.parts else "unknown"
                retention = self.retention_days_by_stream.get(stream, self.retention_days)
                cutoff = datetime.now(timezone.utc) - timedelta(days=retention)
                if datetime.fromtimestamp(path.stat().st_mtime, timezone.utc) < cutoff:
                    path.unlink()
            except OSError:
                continue

    def health(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "default_retention_days": int(self.retention_days),
            "retention_days_by_stream": dict(self.retention_days_by_stream),
            "write_counts": dict(self._write_counts),
            "last_write_at": dict(self._last_write_at),
            "last_path": dict(self._last_path),
            "write_failures": int(self._write_failures),
            "last_error": self._last_error,
        }

    def append_flow_bar(
        self,
        *,
        market: str,
        symbol: str,
        timeframe: str,
        bar_timestamp: Any,
        row: dict[str, Any],
    ) -> Path:
        safe_symbol = str(symbol).upper().replace("/", "").replace(":", "").replace("-", "")
        stream = f"flow/{str(market).lower()}/{safe_symbol}/{str(timeframe).lower()}"
        payload = {
            "market": str(market).lower(),
            "symbol": safe_symbol,
            "timeframe": str(timeframe).lower(),
            "bar_timestamp": str(bar_timestamp),
            "row": row,
        }
        return self.append(stream, payload, durable=True)

    def append_depth_bar(
        self,
        *,
        symbol: str,
        timeframe: str,
        bar_timestamp: Any,
        row: dict[str, Any],
    ) -> Path:
        safe_symbol = str(symbol).upper().replace("/", "").replace(":", "").replace("-", "")
        stream = f"depth/{safe_symbol}/{str(timeframe).lower()}"
        payload = {
            "symbol": safe_symbol,
            "timeframe": str(timeframe).lower(),
            "bar_timestamp": str(bar_timestamp),
            "source_quality": "BINANCE_PARTIAL_TOP20_DEPTH_STREAM",
            "row": row,
        }
        return self.append(stream, payload, durable=True)

    def append_closed_candle(
        self,
        *,
        symbol: str,
        timeframe: str,
        candle_time: Any,
        row: dict[str, Any],
    ) -> Path:
        """Persist a closed OHLCV input for gap-aware restart recovery.

        Raw aggTrade/depth archives are not sufficient to reconstruct the
        closed-candle clock.  This compact JSONL stream is intentionally
        append-only and independent from the bounded in-memory candle cache.
        """

        stamp = candle_time
        if isinstance(stamp, datetime):
            event_time = stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)
        else:
            event_time = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
            if event_time.tzinfo is None:
                event_time = event_time.replace(tzinfo=timezone.utc)
        safe_symbol = str(symbol).replace("/", "_").replace(":", "_")
        stream = f"candles/{safe_symbol}/{str(timeframe).lower()}"
        payload = {
            "symbol": symbol,
            "timeframe": timeframe,
            "candle_time": event_time.astimezone(timezone.utc).isoformat(),
            "row": row,
        }
        return self.append(stream, payload, durable=True)
