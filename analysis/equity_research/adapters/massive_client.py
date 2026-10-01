"""Small, rate-limit-aware client for the Massive REST API."""

from __future__ import annotations

import time
from typing import Any, Callable

import requests


DEFAULT_BASE_URL = "https://api.massive.com"


class MassiveRequestError(RuntimeError):
    """Raised when Massive returns an unusable response."""


class MassiveClient:
    """Authenticated JSON client that never places the API key in a URL."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        min_interval_seconds: float = 12.1,
        timeout_seconds: float = 30.0,
        session: requests.Session | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        key = str(api_key).strip()
        if not key:
            raise ValueError("Massive API key is required")
        self.base_url = base_url.rstrip("/")
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {key}",
                "Accept": "application/json",
                "User-Agent": "TradeBOTU-equity-research/1.0",
            }
        )
        self._clock = clock
        self._sleeper = sleeper
        self._last_request_started: float | None = None

    def _throttle(self) -> None:
        if self._last_request_started is None:
            return
        remaining = self.min_interval_seconds - (self._clock() - self._last_request_started)
        if remaining > 0:
            self._sleeper(remaining)

    def get_json(self, path: str, *, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET one endpoint and return a JSON object.

        Authentication is sent only in the Authorization header so logs and
        exception URLs cannot expose the API key.
        """

        if not path.startswith("/"):
            raise ValueError("Massive API path must start with '/'")
        self._throttle()
        self._last_request_started = self._clock()
        try:
            response = self.session.get(
                f"{self.base_url}{path}",
                params=params or {},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            suffix = f" (HTTP {status})" if status is not None else ""
            raise MassiveRequestError(f"Massive request failed for {path}{suffix}") from exc
        except ValueError as exc:
            raise MassiveRequestError(f"Massive returned non-JSON data for {path}") from exc
        if not isinstance(payload, dict):
            raise MassiveRequestError(f"Massive returned a non-object payload for {path}")
        if str(payload.get("status", "OK")).upper() not in {"OK", "SUCCESS"}:
            message = str(payload.get("error") or payload.get("message") or "provider error")
            raise MassiveRequestError(f"Massive rejected {path}: {message}")
        return payload
