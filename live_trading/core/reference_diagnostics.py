"""Secret-free operational diagnostics for the reference shadow runtime."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading


MAX_BYTES = 2 * 1024 * 1024
_locks: dict[str, threading.Lock] = {}


def append(path: str | Path, event: str, payload: dict | None = None) -> None:
    """Append a bounded JSONL diagnostic without affecting runtime safety."""
    record = {
        "at": datetime.now(timezone.utc).isoformat(),
        "event": str(event),
    }
    if payload:
        record.update(payload)
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        lock = _locks.setdefault(str(target), threading.Lock())
        with lock:
            if target.exists() and target.stat().st_size >= MAX_BYTES:
                try:
                    os.replace(target, target.with_suffix(target.suffix + ".1"))
                except OSError:
                    pass
            with target.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                        separators=(",", ":"), allow_nan=False) + "\n")
                stream.flush()
    except (OSError, TypeError, ValueError):
        # Diagnostics are secondary to fail-closed observation behavior.
        return

