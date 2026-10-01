# -*- coding: utf-8 -*-
"""Timestamp-audited external spot event-window collection.

This module intentionally fetches bounded event windows rather than building a
full tick warehouse. Coinbase reports maker side, so taker side is the inverse.
Kraken's public Trades endpoint reports taker side directly.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

import numpy as np
import pandas as pd

from data.microstructure import atomic_write_parquet, normalize_symbol


COINBASE_TRADES_URL = (
    "https://api.coinbase.com/api/v3/brokerage/market/products/"
    "{product_id}/ticker"
)
KRAKEN_TRADES_URL = "https://api.kraken.com/0/public/Trades"
DEFAULT_OUTPUT_DIR = Path("data/cross_venue_spot")
MAX_PAGE_SIZE = 1000


def _utc_naive(value: Any) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def _fetch_json(
    url: str,
    *,
    retries: int = 4,
    timeout_s: int = 60,
    sleep_s: float = 0.5,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        request = urllib_request.Request(
            url,
            headers={
                "User-Agent": "TradeBOTU-cross-venue-research/1.0",
                "cache-control": "no-cache",
                "Accept": "application/json",
            },
        )
        try:
            with urllib_request.urlopen(request, timeout=timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("external venue response is not a JSON object")
            return payload
        except (
            urllib_error.HTTPError,
            urllib_error.URLError,
            TimeoutError,
            json.JSONDecodeError,
        ) as exc:
            last_error = exc
            if attempt >= retries:
                raise
            time.sleep(sleep_s * (2**attempt))
    if last_error:
        raise last_error
    raise RuntimeError("external venue fetch failed without an exception")


def coinbase_window_url(
    symbol: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    limit: int = MAX_PAGE_SIZE,
) -> str:
    symbol_key = normalize_symbol(symbol).replace("USDT", "")
    product_id = f"{symbol_key}-USD"
    query = urllib_parse.urlencode(
        {
            "limit": min(int(limit), MAX_PAGE_SIZE),
            "start": int(np.floor(_utc_naive(start).timestamp())),
            "end": int(np.ceil(_utc_naive(end).timestamp())),
        }
    )
    return f"{COINBASE_TRADES_URL.format(product_id=product_id)}?{query}"


def kraken_window_url(
    symbol: str,
    since: pd.Timestamp,
    *,
    count: int = MAX_PAGE_SIZE,
) -> str:
    symbol_key = normalize_symbol(symbol).replace("USDT", "")
    since_ns = int(_utc_naive(since).value)
    query = urllib_parse.urlencode(
        {
            "pair": f"{symbol_key}USD",
            "since": since_ns,
            "count": min(int(count), MAX_PAGE_SIZE),
        }
    )
    return f"{KRAKEN_TRADES_URL}?{query}"


def normalize_coinbase_trades(payload: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for item in payload.get("trades", []):
        maker_side = str(item.get("side", "")).strip().upper()
        taker_side = {"BUY": "SELL", "SELL": "BUY"}.get(maker_side, "UNKNOWN")
        price = pd.to_numeric(item.get("price"), errors="coerce")
        size = pd.to_numeric(item.get("size"), errors="coerce")
        rows.append(
            {
                "trade_id": str(item.get("trade_id", "")),
                "timestamp": pd.to_datetime(
                    item.get("time"),
                    utc=True,
                    errors="coerce",
                ).tz_localize(None),
                "price": price,
                "size": size,
                "quote_notional": price * size,
                "taker_side": taker_side,
                "reported_side": maker_side,
            }
        )
    return _normalize_trade_frame(rows)


def normalize_kraken_trades(payload: dict[str, Any]) -> tuple[pd.DataFrame, str | None]:
    errors = payload.get("error", [])
    if errors:
        raise ValueError(f"Kraken returned errors: {errors}")
    result = payload.get("result", {})
    pair_keys = [key for key in result if key != "last"]
    rows = []
    for key in pair_keys:
        for item in result.get(key, []):
            if len(item) < 4:
                continue
            price = pd.to_numeric(item[0], errors="coerce")
            size = pd.to_numeric(item[1], errors="coerce")
            taker_side = {"b": "BUY", "s": "SELL"}.get(
                str(item[3]).lower(),
                "UNKNOWN",
            )
            rows.append(
                {
                    "trade_id": str(item[6]) if len(item) > 6 else "",
                    "timestamp": pd.to_datetime(
                        float(item[2]),
                        unit="s",
                        utc=True,
                        errors="coerce",
                    ).tz_localize(None),
                    "price": price,
                    "size": size,
                    "quote_notional": price * size,
                    "taker_side": taker_side,
                    "reported_side": str(item[3]).lower(),
                }
            )
    return _normalize_trade_frame(rows), (
        str(result.get("last")) if result.get("last") is not None else None
    )


def _normalize_trade_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    columns = (
        "trade_id",
        "timestamp",
        "price",
        "size",
        "quote_notional",
        "taker_side",
        "reported_side",
    )
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        return frame
    frame = frame.dropna(subset=["timestamp", "price", "size"])
    frame = frame[frame["price"].gt(0.0) & frame["size"].gt(0.0)]
    dedupe = ["trade_id"] if frame["trade_id"].ne("").all() else [
        "timestamp",
        "price",
        "size",
        "taker_side",
    ]
    return (
        frame.drop_duplicates(dedupe)
        .sort_values(["timestamp", "trade_id"])
        .reset_index(drop=True)
    )


def fetch_coinbase_window(
    symbol: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    fetch_json: Callable[[str], dict[str, Any]] = _fetch_json,
    max_pages: int = 200,
    sleep_s: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Page backward until the full [start, end) interval is covered."""

    start_ts = _utc_naive(start)
    end_ts = _utc_naive(end)
    cursor_end = end_ts
    frames: list[pd.DataFrame] = []
    complete = False
    pages = 0
    for _ in range(max_pages):
        payload = fetch_json(
            coinbase_window_url(symbol, start_ts, cursor_end)
        )
        page = normalize_coinbase_trades(payload)
        pages += 1
        if page.empty:
            complete = True
            break
        frames.append(page)
        earliest = page["timestamp"].min()
        if earliest <= start_ts or len(page) < MAX_PAGE_SIZE:
            complete = True
            break
        # Coinbase accepts only integer-second UNIX timestamps. Overlap the
        # boundary second and deduplicate by trade_id to avoid silent gaps.
        next_end = earliest.floor("s") + pd.Timedelta(seconds=1)
        if next_end >= cursor_end:
            break
        cursor_end = next_end
        if sleep_s:
            time.sleep(sleep_s)
    merged = _merge_window_frames(frames, start_ts, end_ts)
    return merged, {
        "venue": "coinbase",
        "pages": pages,
        "complete": bool(complete),
        "window_start": start_ts.isoformat(),
        "window_end_exclusive": end_ts.isoformat(),
        "trades": int(len(merged)),
        "side_semantics": "reported_maker_side_inverted_to_taker_side",
    }


def fetch_kraken_window(
    symbol: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    fetch_json: Callable[[str], dict[str, Any]] = _fetch_json,
    max_pages: int = 200,
    sleep_s: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Page forward using Kraken's nanosecond `last` cursor."""

    start_ts = _utc_naive(start)
    end_ts = _utc_naive(end)
    cursor = start_ts
    frames: list[pd.DataFrame] = []
    complete = False
    pages = 0
    for _ in range(max_pages):
        payload = fetch_json(kraken_window_url(symbol, cursor))
        page, last = normalize_kraken_trades(payload)
        pages += 1
        if page.empty:
            complete = True
            break
        frames.append(page)
        latest = page["timestamp"].max()
        if latest >= end_ts or len(page) < MAX_PAGE_SIZE:
            complete = True
            break
        if last is None:
            break
        next_cursor = pd.to_datetime(
            int(last),
            unit="ns",
            utc=True,
            errors="coerce",
        ).tz_localize(None)
        if pd.isna(next_cursor) or next_cursor <= cursor:
            break
        cursor = next_cursor
        if sleep_s:
            time.sleep(sleep_s)
    merged = _merge_window_frames(frames, start_ts, end_ts)
    return merged, {
        "venue": "kraken",
        "pages": pages,
        "complete": bool(complete),
        "window_start": start_ts.isoformat(),
        "window_end_exclusive": end_ts.isoformat(),
        "trades": int(len(merged)),
        "side_semantics": "reported_taker_side",
    }


def _merge_window_frames(
    frames: list[pd.DataFrame],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    if not frames:
        return _normalize_trade_frame([])
    merged = _normalize_trade_frame(
        pd.concat(frames, ignore_index=True).to_dict("records")
    )
    return merged[
        merged["timestamp"].ge(start) & merged["timestamp"].lt(end)
    ].reset_index(drop=True)


def aggregate_event_window(
    trades: pd.DataFrame,
    *,
    symbol: str,
    venue: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    complete: bool,
    pages: int,
) -> dict[str, Any]:
    start_ts = _utc_naive(start)
    end_ts = _utc_naive(end)
    if trades.empty:
        return {
            "symbol": normalize_symbol(symbol).replace("USDT", ""),
            "venue": venue,
            "window_start": start_ts,
            "window_end_exclusive": end_ts,
            "complete": bool(complete),
            "pages": int(pages),
            "trades": 0,
            "open": np.nan,
            "high": np.nan,
            "low": np.nan,
            "close": np.nan,
            "quote_volume": 0.0,
            "taker_buy_quote": 0.0,
            "taker_sell_quote": 0.0,
            "taker_delta_ratio": np.nan,
            "event_return_bps": np.nan,
        }
    quote = pd.to_numeric(trades["quote_notional"], errors="coerce")
    buy = float(quote[trades["taker_side"].eq("BUY")].sum())
    sell = float(quote[trades["taker_side"].eq("SELL")].sum())
    denominator = buy + sell
    prices = pd.to_numeric(trades["price"], errors="coerce")
    return {
        "symbol": normalize_symbol(symbol).replace("USDT", ""),
        "venue": venue,
        "window_start": start_ts,
        "window_end_exclusive": end_ts,
        "complete": bool(complete),
        "pages": int(pages),
        "trades": int(len(trades)),
        "open": float(prices.iloc[0]),
        "high": float(prices.max()),
        "low": float(prices.min()),
        "close": float(prices.iloc[-1]),
        "quote_volume": float(quote.sum()),
        "taker_buy_quote": buy,
        "taker_sell_quote": sell,
        "taker_delta_ratio": (
            float((buy - sell) / denominator) if denominator > 0.0 else np.nan
        ),
        "event_return_bps": float(
            (float(prices.iloc[-1]) / float(prices.iloc[0]) - 1.0) * 10000.0
        ),
    }


def collect_event_window(
    symbol: str,
    event_timestamp: pd.Timestamp,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    start = _utc_naive(event_timestamp)
    end = start + pd.Timedelta(hours=1)
    symbol_key = normalize_symbol(symbol).replace("USDT", "")
    path = (
        Path(output_dir)
        / "event_windows"
        / symbol_key
        / f"{start.strftime('%Y%m%dT%H%M%S')}.parquet"
    )
    if path.exists() and not overwrite:
        frame = pd.read_parquet(path)
        return frame, {
            "symbol": symbol_key,
            "event_timestamp": start.isoformat(),
            "status": "EXISTING",
            "path": str(path),
        }

    coinbase, coinbase_meta = fetch_coinbase_window(symbol_key, start, end)
    kraken, kraken_meta = fetch_kraken_window(symbol_key, start, end)
    rows = [
        aggregate_event_window(
            coinbase,
            symbol=symbol_key,
            venue="coinbase",
            start=start,
            end=end,
            complete=coinbase_meta["complete"],
            pages=coinbase_meta["pages"],
        ),
        aggregate_event_window(
            kraken,
            symbol=symbol_key,
            venue="kraken",
            start=start,
            end=end,
            complete=kraken_meta["complete"],
            pages=kraken_meta["pages"],
        ),
    ]
    frame = pd.DataFrame(rows)
    atomic_write_parquet(frame, path)
    status = (
        "COMPLETE"
        if frame["complete"].all() and frame["trades"].gt(0).all()
        else "INCOMPLETE"
    )
    return frame, {
        "symbol": symbol_key,
        "event_timestamp": start.isoformat(),
        "status": status,
        "path": str(path),
        "coinbase": coinbase_meta,
        "kraken": kraken_meta,
    }


__all__ = [
    "aggregate_event_window",
    "coinbase_window_url",
    "collect_event_window",
    "fetch_coinbase_window",
    "fetch_kraken_window",
    "kraken_window_url",
    "normalize_coinbase_trades",
    "normalize_kraken_trades",
]
