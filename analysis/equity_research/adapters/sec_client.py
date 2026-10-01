"""Fair-access client for public SEC EDGAR JSON resources."""

from __future__ import annotations

import time
import threading
from typing import Any, Callable

import requests


class SecRequestError(RuntimeError):
    """Raised when a public SEC resource cannot be retrieved."""


class SharedSecRateLimiter:
    """Thread-safe limiter for the aggregate EDGAR request-start rate."""

    def __init__(
        self,
        requests_per_second: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        rate = float(requests_per_second)
        if rate <= 0:
            raise ValueError("requests_per_second must be positive")
        self.interval = 1.0 / rate
        self._clock = clock
        self._sleeper = sleeper
        self._lock = threading.Lock()
        self._last_started: float | None = None

    def wait(self) -> None:
        with self._lock:
            if self._last_started is not None:
                remaining = self.interval - (self._clock() - self._last_started)
                if remaining > 0:
                    self._sleeper(remaining)
            self._last_started = self._clock()


class SecClient:
    def __init__(
        self,
        user_agent: str,
        *,
        min_interval_seconds: float = 0.21,
        timeout_seconds: float = 30.0,
        session: requests.Session | None = None,
        shared_rate_limiter: SharedSecRateLimiter | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        identity = str(user_agent).strip()
        if not identity:
            raise ValueError("SEC_USER_AGENT is required")
        self.session = session or requests.Session()
        self.session.headers.update(
            {"User-Agent": identity, "Accept-Encoding": "gzip, deflate"}
        )
        self.min_interval_seconds = max(0.1, float(min_interval_seconds))
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.shared_rate_limiter = shared_rate_limiter
        self._clock = clock
        self._sleeper = sleeper
        self._last_request_started: float | None = None

    def _throttle(self) -> None:
        if self.shared_rate_limiter is not None:
            self.shared_rate_limiter.wait()
            return
        if self._last_request_started is None:
            return
        remaining = self.min_interval_seconds - (self._clock() - self._last_request_started)
        if remaining > 0:
            self._sleeper(remaining)

    def get_json(self, url: str) -> dict[str, Any]:
        allowed = ("https://data.sec.gov/", "https://www.sec.gov/files/")
        if not url.startswith(allowed):
            raise ValueError("SEC JSON URL must use an approved SEC public-data host")
        self._throttle()
        self._last_request_started = self._clock()
        try:
            response = self.session.get(url, timeout=self.timeout_seconds)
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            suffix = f" (HTTP {status})" if status is not None else ""
            raise SecRequestError(f"SEC request failed{suffix}") from exc
        except ValueError as exc:
            raise SecRequestError("SEC returned non-JSON data") from exc
        if not isinstance(payload, dict):
            raise SecRequestError("SEC returned a non-object JSON payload")
        return payload

    def get_bytes(self, url: str) -> bytes:
        """Retrieve a filing/archive resource under SEC fair-access limits."""

        allowed = (
            "https://www.sec.gov/Archives/",
            "https://www.sec.gov/ixviewer/",
        )
        if not url.startswith(allowed):
            raise ValueError("SEC document URL must use an approved SEC archive host")
        self._throttle()
        self._last_request_started = self._clock()
        try:
            response = self.session.get(url, timeout=self.timeout_seconds)
            response.raise_for_status()
            return bytes(response.content)
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            suffix = f" (HTTP {status})" if status is not None else ""
            raise SecRequestError(f"SEC document request failed{suffix}") from exc
