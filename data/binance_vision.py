# -*- coding: utf-8 -*-
"""Small shared client helpers for Binance Vision daily archives."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from urllib import error as urllib_error
from urllib import request as urllib_request

import pandas as pd


def closed_daily_range(
    *,
    days: int,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[pd.Timestamp]:
    end = (
        pd.Timestamp(end_date).normalize()
        if end_date
        else pd.Timestamp(datetime.now(timezone.utc)).normalize() - pd.Timedelta(days=1)
    )
    start = (
        pd.Timestamp(start_date).normalize()
        if start_date
        else end - pd.Timedelta(days=max(0, int(days) - 1))
    )
    if start > end:
        return []
    return list(pd.date_range(start, end, freq="D"))


def fetch_zip_bytes(
    url: str,
    *,
    user_agent: str = "TradeBOTU-binance-vision/1.0",
    retries: int = 3,
    sleep_s: float = 1.0,
    timeout_s: int = 90,
) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(int(retries) + 1):
        try:
            request = urllib_request.Request(url, headers={"User-Agent": user_agent})
            with urllib_request.urlopen(request, timeout=int(timeout_s)) as response:
                return response.read()
        except (urllib_error.HTTPError, urllib_error.URLError, TimeoutError) as exc:
            last_exc = exc
            if isinstance(exc, urllib_error.HTTPError) and exc.code == 404:
                raise
            if attempt >= retries:
                raise
            time.sleep(float(sleep_s) * (2**attempt))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Binance Vision fetch failed without an exception")


__all__ = ["closed_daily_range", "fetch_zip_bytes", "urllib_error"]
