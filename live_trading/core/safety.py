# -*- coding: utf-8 -*-
"""Operational safety primitives shared by the live orchestrator."""

from __future__ import annotations

import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .config import logger


class ProcessLock:
    """Cross-platform single-process lock for one live runtime directory."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._handle = None
        self._locked = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self.path, "a+", encoding="utf-8")
        try:
            if os.name == "nt":
                import msvcrt
                self._handle.seek(0)
                self._handle.write("0")
                self._handle.flush()
                self._handle.seek(0)
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:  # pragma: no cover - exercised on Linux deployments
                import fcntl
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._locked = True
            self._handle.seek(0)
            self._handle.truncate()
            self._handle.write(json.dumps({
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "started_at": datetime.now(timezone.utc).isoformat(),
            }))
            self._handle.flush()
        except Exception as exc:
            try:
                self._handle.close()
            finally:
                self._handle = None
            raise RuntimeError(f"another live process already owns {self.path}") from exc

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            if self._locked:
                if os.name == "nt":
                    import msvcrt
                    self._handle.seek(0)
                    msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:  # pragma: no cover
                    import fcntl
                    fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        except Exception as exc:
            logger.warning("process lock release failed: %s", exc)
        finally:
            self._handle.close()
            self._handle = None
            self._locked = False


class CircuitBreaker:
    """Manual-reset breaker for repeated runtime/API failures."""

    def __init__(self, threshold: int = 5):
        self.threshold = max(1, int(threshold))
        self.consecutive_errors = 0
        self.tripped = False
        self.reason = ""
        self.tripped_at: Optional[str] = None

    def record_success(self) -> None:
        if not self.tripped:
            self.consecutive_errors = 0

    def record_error(self, reason: str) -> bool:
        if self.tripped:
            return True
        self.consecutive_errors += 1
        if self.consecutive_errors >= self.threshold:
            self.tripped = True
            self.reason = str(reason)
            self.tripped_at = datetime.now(timezone.utc).isoformat()
            logger.critical("CIRCUIT BREAKER TRIPPED: %s", self.reason)
        return self.tripped

    def reset(self) -> None:
        self.consecutive_errors = 0
        self.tripped = False
        self.reason = ""
        self.tripped_at = None

    def as_dict(self) -> dict:
        return {
            "tripped": self.tripped,
            "reason": self.reason,
            "consecutive_errors": self.consecutive_errors,
            "threshold": self.threshold,
            "tripped_at": self.tripped_at,
        }


def kill_switch_active(path: str | Path) -> bool:
    """A file-based kill switch is intentionally simple and auditable."""
    target = Path(path)
    if not target.is_absolute():
        target = Path(__file__).resolve().parents[2] / target
    return target.exists()
