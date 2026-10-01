"""Cache-first Yahoo chart adapter for research-only daily BIST pilot data."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, time as dt_time, timezone
from pathlib import Path
from typing import Any

import pandas as pd


CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart"


def _period_timestamp(value: date | str, *, end: bool = False) -> int:
    parsed = pd.Timestamp(value).date()
    local = pd.Timestamp(datetime.combine(parsed, dt_time.min), tz="Europe/Istanbul")
    if end:
        local += pd.Timedelta(days=1)
    return int(local.tz_convert("UTC").timestamp())


def yahoo_symbol(symbol: str) -> str:
    normalized = symbol.strip().upper()
    return normalized if normalized.endswith(".IS") else f"{normalized}.IS"


@dataclass(frozen=True)
class YahooDailyResult:
    symbol: str
    raw_path: Path
    raw_sha256: str
    fetched_at_utc: str
    cache_hit: bool
    bars: list[dict[str, Any]]


class YahooDailyClient:
    def __init__(
        self,
        cache_dir: Path,
        *,
        min_interval_seconds: float = 2.0,
        max_network_requests: int = 10,
        timeout_seconds: float = 30.0,
    ) -> None:
        if min_interval_seconds < 1.0:
            raise ValueError("min_interval_seconds must be >= 1")
        self.cache_dir = Path(cache_dir)
        self.min_interval_seconds = float(min_interval_seconds)
        self.max_network_requests = int(max_network_requests)
        self.timeout_seconds = float(timeout_seconds)
        self.network_requests = 0
        self._last_request: float | None = None

    def fetch(self, symbol: str, start: date | str, end: date | str) -> YahooDailyResult:
        provider_symbol = yahoo_symbol(symbol)
        start_date = pd.Timestamp(start).date().isoformat()
        end_date = pd.Timestamp(end).date().isoformat()
        safe_symbol = provider_symbol.replace("^", "_")
        raw_path = self.cache_dir / f"{safe_symbol}_{start_date}_{end_date}.json"
        meta_path = raw_path.with_suffix(".json.meta.json")
        url = f"{CHART_URL}/{urllib.parse.quote(provider_symbol)}?" + urllib.parse.urlencode(
            {
                "period1": _period_timestamp(start_date),
                "period2": _period_timestamp(end_date, end=True),
                "interval": "1d",
                "events": "div,splits",
            }
        )

        if raw_path.exists() and meta_path.exists():
            raw = raw_path.read_bytes()
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            digest = hashlib.sha256(raw).hexdigest()
            if meta.get("sha256") != digest:
                raise ValueError(f"Yahoo cache hash mismatch: {raw_path}")
            return YahooDailyResult(
                provider_symbol,
                raw_path,
                digest,
                str(meta["fetched_at_utc"]),
                True,
                parse_chart_response(raw),
            )

        if self.network_requests >= self.max_network_requests:
            raise RuntimeError("Yahoo daily network-request budget exhausted")
        if self._last_request is not None:
            elapsed = time.monotonic() - self._last_request
            if elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 TradeBOTU-Research/0.1"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read()
                status = int(response.status)
        except (urllib.error.HTTPError, urllib.error.URLError) as exc:
            raise RuntimeError(f"Yahoo chart request failed: {provider_symbol}: {exc}") from exc
        finally:
            self._last_request = time.monotonic()
            self.network_requests += 1
        if status != 200:
            raise RuntimeError(f"Yahoo chart returned HTTP {status}: {provider_symbol}")

        bars = parse_chart_response(raw)
        fetched_at = datetime.now(timezone.utc).isoformat()
        digest = hashlib.sha256(raw).hexdigest()
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = raw_path.with_suffix(".json.part")
        temp_meta = meta_path.with_suffix(".json.part")
        temp_path.write_bytes(raw)
        temp_meta.write_text(
            json.dumps(
                {
                    "schema_version": "yahoo_daily_cache_v1",
                    "provider": "YAHOO_FINANCE_PUBLIC_CHART_UNOFFICIAL",
                    "url": url,
                    "fetched_at_utc": fetched_at,
                    "sha256": digest,
                    "byte_count": len(raw),
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        temp_path.replace(raw_path)
        temp_meta.replace(meta_path)
        return YahooDailyResult(provider_symbol, raw_path, digest, fetched_at, False, bars)


def parse_chart_response(raw: bytes) -> list[dict[str, Any]]:
    payload = json.loads(raw)
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise ValueError(f"Yahoo chart error: {chart['error']}")
    results = chart.get("result") or []
    if len(results) != 1:
        raise ValueError("Yahoo chart response must contain exactly one result")
    result = results[0]
    timestamps = result.get("timestamp") or []
    quote_sets = result.get("indicators", {}).get("quote") or []
    if not quote_sets:
        raise ValueError("Yahoo chart response has no quote data")
    quote = quote_sets[0]
    adj_sets = result.get("indicators", {}).get("adjclose") or []
    adjusted = adj_sets[0].get("adjclose", []) if adj_sets else []
    meta = result.get("meta", {})
    bars: list[dict[str, Any]] = []
    for index, epoch in enumerate(timestamps):
        values = {key: (quote.get(key) or [])[index] for key in ("open", "high", "low", "close", "volume")}
        if any(values[key] is None for key in ("open", "high", "low", "close")):
            continue
        stamp = pd.Timestamp(epoch, unit="s", tz="UTC")
        bars.append(
            {
                "provider_symbol": str(meta.get("symbol", "")),
                "currency": str(meta.get("currency", "")),
                "timestamp_utc": stamp.isoformat(),
                "session_date": stamp.tz_convert("Europe/Istanbul").date().isoformat(),
                "open": float(values["open"]),
                "high": float(values["high"]),
                "low": float(values["low"]),
                "close": float(values["close"]),
                "adj_close": float(adjusted[index]) if index < len(adjusted) and adjusted[index] is not None else None,
                "volume": int(values["volume"] or 0),
            }
        )
    return bars

