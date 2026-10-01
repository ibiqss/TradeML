# -*- coding: utf-8 -*-
"""Incremental Binance Futures long-history context updater.

Active futures context intentionally excludes open interest and long/short
ratio endpoints because their public history window is too short for this
research workspace. Supported contexts are funding, premium index, mark price,
and index price.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

import pandas as pd

try:  # pragma: no cover - exercised indirectly when ccxt is installed
    import ccxt
except ModuleNotFoundError:  # pragma: no cover - fallback is tested via behavior
    ccxt = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.historical_schema import normalize_timestamp_series  # noqa: E402
from data.futures_context import (  # noqa: E402
    FUTURES_CONTEXT_DIR,
    LONG_HISTORY_CONTEXTS,
    atomic_write_context,
    context_output_path,
    coverage_report,
    merge_context_frames,
    normalize_context_name,
    normalize_funding_response,
    normalize_premium_index_response,
    normalize_price_kline_response,
    normalize_symbol,
    read_context_table,
    validate_context_frame,
)


logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def _exchange():
    if ccxt is None:
        return None
    return ccxt.binance({"enableRateLimit": True, "timeout": 30_000, "options": {"defaultType": "future"}})


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def _ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def _timeframe_delta(timeframe: str) -> timedelta:
    value = str(timeframe).strip().lower()
    if value not in {
        "1m",
        "3m",
        "5m",
        "15m",
        "30m",
        "1h",
        "2h",
        "4h",
        "6h",
        "8h",
        "12h",
        "1d",
        "3d",
        "1w",
    }:
        raise ValueError(f"unsupported timeframe: {timeframe}")
    unit = value[-1]
    amount = int(value[:-1])
    if unit == "m":
        return timedelta(minutes=amount)
    if unit == "h":
        return timedelta(hours=amount)
    if unit == "d":
        return timedelta(days=amount)
    if unit == "w":
        return timedelta(weeks=amount)
    raise ValueError(f"unsupported timeframe: {timeframe}")


def _last_closed_kline_open_ms(timeframe: str) -> int:
    delta = _timeframe_delta(timeframe)
    now = pd.Timestamp(datetime.now(timezone.utc)).floor(delta)
    last_closed_open = now - pd.Timedelta(delta)
    return int(last_closed_open.timestamp() * 1000)


def _filter_closed_period_rows(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    if df.empty or "timestamp" not in df.columns:
        return df
    delta = pd.Timedelta(_timeframe_delta(timeframe))
    now_floor = pd.Timestamp(datetime.now(timezone.utc)).floor(delta).tz_localize(None)
    out = df.copy()
    out["timestamp"] = normalize_timestamp_series(out["timestamp"])
    return out[out["timestamp"] + delta <= now_floor].reset_index(drop=True)


def _read_existing(path: Path, context: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["timestamp"])
    return read_context_table(path, context, strict=True)


def _direct_rest_request(endpoint: str, params: dict[str, Any]) -> list[Any]:
    endpoint_paths = {
        "funding": "/fapi/v1/fundingRate",
        "premium_index": "/fapi/v1/premiumIndexKlines",
        "mark_price": "/fapi/v1/markPriceKlines",
        "index_price": "/fapi/v1/indexPriceKlines",
    }
    path = endpoint_paths.get(endpoint)
    if path is None:
        raise ValueError(f"unsupported endpoint: {endpoint}")
    query = urllib_parse.urlencode(params)
    req = urllib_request.Request(f"https://fapi.binance.com{path}?{query}", headers={"User-Agent": "TradeBOTU/1.0"})
    with urllib_request.urlopen(req, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, list):
        raise RuntimeError(f"unexpected Binance response for {endpoint}: {payload}")
    return payload


def _request_json(exchange, endpoint: str, params: dict[str, Any]) -> list[Any]:
    for attempt in range(4):
        try:
            if exchange is None:
                payload = _direct_rest_request(endpoint, params)
            elif endpoint == "funding":
                payload = exchange.fapiPublicGetFundingRate(params)
            elif endpoint == "premium_index":
                payload = exchange.fapiPublicGetPremiumIndexKlines(params)
            elif endpoint == "mark_price":
                payload = exchange.fapiPublicGetMarkPriceKlines(params)
            elif endpoint == "index_price":
                payload = exchange.fapiPublicGetIndexPriceKlines(params)
            else:
                raise ValueError(f"unsupported endpoint: {endpoint}")
            if endpoint == "funding":
                valid_shape = all(isinstance(item, dict) for item in payload)
            else:
                valid_shape = all(
                    isinstance(item, (list, tuple)) and len(item) >= 5
                    for item in payload
                )
            if not valid_shape:
                raise ValueError(f"malformed {endpoint} response payload")
            break
        except tuple(
            item
            for item in (
                getattr(ccxt, "RequestTimeout", None) if ccxt is not None else None,
                getattr(ccxt, "NetworkError", None) if ccxt is not None else None,
                getattr(ccxt, "ExchangeNotAvailable", None) if ccxt is not None else None,
                urllib_error.URLError,
                TimeoutError,
            )
            if item is not None
        ) as exc:
            if attempt >= 3:
                raise
            delay = 1.5 * (2**attempt)
            logger.warning("  futures context fetch network error (%s); retry %s/3 in %.1fs", type(exc).__name__, attempt + 1, delay)
            time.sleep(delay)
    return payload


def fetch_funding_rows(
    symbol: str,
    *,
    start_ms: int,
    end_ms: int,
    limit: int = 1000,
    sleep_s: float = 0.05,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    cursor = int(start_ms)
    symbol_key = normalize_symbol(symbol)
    exchange = _exchange()
    while cursor <= end_ms:
        payload = _request_json(
            exchange,
            "funding",
            {"symbol": symbol_key, "startTime": cursor, "endTime": int(end_ms), "limit": int(limit)},
        )
        if not payload:
            break
        rows.extend(payload)
        last_time = max(int(item["fundingTime"]) for item in payload if "fundingTime" in item)
        next_cursor = last_time + 1
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(payload) < limit:
            break
        time.sleep(float(sleep_s))
    return normalize_funding_response(rows)


def fetch_premium_index_rows(
    symbol: str,
    *,
    start_ms: int,
    end_ms: int,
    interval: str = "1h",
    limit: int = 1500,
    sleep_s: float = 0.05,
) -> pd.DataFrame:
    rows: list[Any] = []
    cursor = int(start_ms)
    symbol_key = normalize_symbol(symbol)
    exchange = _exchange()
    while cursor <= end_ms:
        payload = _request_json(
            exchange,
            "premium_index",
            {"symbol": symbol_key, "interval": interval, "startTime": cursor, "endTime": int(end_ms), "limit": int(limit)},
        )
        if not payload:
            break
        rows.extend(payload)
        timestamps = [int(item[0]) for item in payload if len(item) > 0]
        if not timestamps:
            break
        last_time = max(timestamps)
        next_cursor = last_time + 1
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(payload) < limit:
            break
        time.sleep(float(sleep_s))
    return normalize_premium_index_response(rows, symbol=symbol_key)


def fetch_price_kline_rows(
    symbol: str,
    context: str,
    *,
    start_ms: int,
    end_ms: int,
    interval: str = "1h",
    limit: int = 1500,
    sleep_s: float = 0.05,
) -> pd.DataFrame:
    rows: list[Any] = []
    cursor = int(start_ms)
    symbol_key = normalize_symbol(symbol)
    exchange = _exchange()
    while cursor <= end_ms:
        params: dict[str, Any] = {"interval": interval, "startTime": cursor, "endTime": int(end_ms), "limit": int(limit)}
        if context == "index_price":
            params["pair"] = symbol_key
        else:
            params["symbol"] = symbol_key
        payload = _request_json(exchange, context, params)
        if not payload:
            break
        rows.extend(payload)
        timestamps = [int(item[0]) for item in payload if len(item) > 0]
        if not timestamps:
            break
        last_time = max(timestamps)
        next_cursor = last_time + 1
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(payload) < limit:
            break
        time.sleep(float(sleep_s))
    return normalize_price_kline_response(rows, symbol=symbol_key)


def _start_ms_from_existing(existing: pd.DataFrame, *, days: int, overlap: timedelta) -> int:
    now = datetime.now(timezone.utc)
    default_start = now - timedelta(days=int(days))
    if existing.empty or "timestamp" not in existing.columns:
        return _ms(default_start)
    last_ts = normalize_timestamp_series(existing["timestamp"]).dropna()
    if last_ts.empty:
        return _ms(default_start)
    start = max(default_start.replace(tzinfo=None), last_ts.max().to_pydatetime() - overlap)
    return int(pd.Timestamp(start).tz_localize("UTC", nonexistent="shift_forward", ambiguous="NaT").timestamp() * 1000)


def _failure_report(
    symbol: str,
    context_name: str,
    path: Path,
    existing: pd.DataFrame,
    *,
    dry_run: bool,
    exc: Exception,
    stage: str,
) -> dict[str, Any]:
    return {
        "symbol": normalize_symbol(symbol),
        "context": context_name,
        "dry_run": bool(dry_run),
        "path": str(path),
        "existing_rows": int(len(existing)),
        "fetched_rows": 0,
        "merged_rows": int(len(existing)),
        "validation_errors": [f"{stage} failed: {type(exc).__name__}"],
        "fetch_error": str(exc),
        "coverage": coverage_report(existing, context_name),
        "written": [],
    }


def update_context(
    symbol: str,
    context: str,
    *,
    days: int = 900,
    timeframe: str = "1h",
    output_format: str = "parquet",
    dry_run: bool = False,
    full: bool = False,
    context_dir: str | Path = FUTURES_CONTEXT_DIR,
) -> dict[str, Any]:
    context_name = normalize_context_name(context)
    path = context_output_path(symbol, context_name, timeframe=timeframe, file_format="parquet" if output_format != "csv" else "csv", context_dir=context_dir)
    existing = pd.DataFrame(columns=["timestamp"])

    try:
        existing = pd.DataFrame(columns=["timestamp"]) if full else _read_existing(path, context_name)
        end_ms = _last_closed_kline_open_ms(timeframe) if context_name in {"premium_index", "mark_price", "index_price"} else _now_ms()
        if context_name == "funding":
            start_ms = _start_ms_from_existing(existing, days=days, overlap=timedelta(hours=8))
            fetched = fetch_funding_rows(symbol, start_ms=start_ms, end_ms=end_ms)
        elif context_name == "premium_index":
            start_ms = _start_ms_from_existing(existing, days=days, overlap=_timeframe_delta(timeframe))
            fetched = fetch_premium_index_rows(symbol, start_ms=start_ms, end_ms=end_ms, interval=timeframe)
        elif context_name in {"mark_price", "index_price"}:
            start_ms = _start_ms_from_existing(existing, days=days, overlap=_timeframe_delta(timeframe))
            fetched = fetch_price_kline_rows(symbol, context_name, start_ms=start_ms, end_ms=end_ms, interval=timeframe)
        else:
            raise ValueError(f"unsupported futures context: {context}")
    except tuple(
        item
        for item in (
            getattr(ccxt, "BaseError", None) if ccxt is not None else None,
            OSError,
            RuntimeError,
            urllib_error.URLError,
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            AttributeError,
        )
        if item is not None
    ) as exc:
        return _failure_report(
            symbol,
            context_name,
            path,
            existing,
            dry_run=dry_run,
            exc=exc,
            stage="fetch",
        )

    try:
        if context_name != "funding":
            fetched = _filter_closed_period_rows(fetched, timeframe)
        merged = merge_context_frames(
            existing,
            fetched,
            context_name,
            expected_symbol=symbol,
        )
        errors = validate_context_frame(
            merged,
            context_name,
            expected_symbol=symbol,
        )
    except (ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
        return _failure_report(
            symbol,
            context_name,
            path,
            existing,
            dry_run=dry_run,
            exc=exc,
            stage="normalization",
        )
    report = {
        "symbol": normalize_symbol(symbol),
        "context": context_name,
        "dry_run": bool(dry_run),
        "full": bool(full),
        "path": str(path),
        "existing_rows": int(len(existing)),
        "fetched_rows": int(len(fetched)),
        "merged_rows": int(len(merged)),
        "validation_errors": errors,
        "max_lookback_days": int(days),
        "coverage": coverage_report(merged, context_name),
        "written": [],
    }
    if errors or dry_run:
        return report

    formats = ["parquet", "csv"] if output_format == "both" else [output_format]
    for fmt in formats:
        out_path = context_output_path(symbol, context_name, timeframe=timeframe, file_format=fmt, context_dir=context_dir)
        atomic_write_context(merged, out_path)
        report["written"].append(str(out_path))
    return report


def update_all(
    symbol: str,
    *,
    context: str = "all",
    days: int = 900,
    timeframe: str = "1h",
    output_format: str = "parquet",
    dry_run: bool = False,
    full: bool = False,
    context_dir: str | Path = FUTURES_CONTEXT_DIR,
) -> list[dict[str, Any]]:
    contexts = list(LONG_HISTORY_CONTEXTS) if context == "all" else [context]
    return [
        update_context(
            symbol,
            item,
            days=days,
            timeframe=timeframe,
            output_format=output_format,
            dry_run=dry_run,
            full=full,
            context_dir=context_dir,
        )
        for item in contexts
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Update Binance Futures long-history context")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument(
        "--context",
        choices=["funding", "premium_index", "premium", "mark_price", "mark", "index_price", "index", "all"],
        default="all",
    )
    parser.add_argument("--days", type=int, default=900)
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--format", choices=["parquet", "csv", "both"], default="parquet")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--context-dir", default=str(FUTURES_CONTEXT_DIR))
    args = parser.parse_args()

    reports = update_all(
        args.symbol,
        context=args.context,
        days=args.days,
        timeframe=args.timeframe,
        output_format=args.format,
        dry_run=args.dry_run,
        full=args.full,
        context_dir=args.context_dir,
    )
    for report in reports:
        status = "PASS" if not report["validation_errors"] else "FAIL"
        logger.info(
            "%s %s | fetched=%s merged=%s dry_run=%s warning=%s",
            report["symbol"],
            report["context"],
            report["fetched_rows"],
            report["merged_rows"],
            report["dry_run"],
            report["coverage"].get("warning"),
        )
        logger.info("  status=%s path=%s", status, report["path"])
    if any(item["validation_errors"] for item in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
