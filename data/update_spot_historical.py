# -*- coding: utf-8 -*-
"""Incremental Binance Spot OHLCV updater for carry-strategy research."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib import parse, request

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "spot_historical"
KLINE_COLUMNS = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "num_trades",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]
TIMEFRAME_MS = {"1h": 3_600_000}


def normalize_klines(raw: list[list[object]]) -> pd.DataFrame:
    if not raw:
        return pd.DataFrame()
    frame = pd.DataFrame(raw, columns=KLINE_COLUMNS)
    frame["timestamp"] = pd.to_datetime(
        pd.to_numeric(frame["timestamp"], errors="coerce"),
        unit="ms",
    )
    columns = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "num_trades",
        "taker_buy_volume",
        "taker_buy_quote_volume",
    ]
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame[["timestamp", *columns]].dropna().sort_values("timestamp").drop_duplicates("timestamp", keep="last")


def _fetch(symbol: str, timeframe: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows: list[list[object]] = []
    cursor = start_ms
    while cursor <= end_ms:
        query = parse.urlencode(
            {
                "symbol": f"{symbol.upper()}USDT",
                "interval": timeframe,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            }
        )
        with request.urlopen(
            f"https://api.binance.com/api/v3/klines?{query}",
            timeout=30,
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if not payload:
            break
        rows.extend(payload)
        next_cursor = int(payload[-1][0]) + TIMEFRAME_MS[timeframe]
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        time.sleep(0.05)
    return normalize_klines(rows)


def update_symbol(symbol: str, *, timeframe: str = "1h", days: int = 900, dry_run: bool = False) -> dict[str, object]:
    if timeframe not in TIMEFRAME_MS:
        raise ValueError(f"unsupported timeframe={timeframe}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{symbol.upper()}USDT_{timeframe}.parquet"
    existing = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    end_ms = (now_ms // TIMEFRAME_MS[timeframe] - 1) * TIMEFRAME_MS[timeframe]
    if existing.empty:
        start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    else:
        last = pd.Timestamp(existing["timestamp"].max())
        start_ms = int(last.timestamp() * 1000) - TIMEFRAME_MS[timeframe]
    fetched = _fetch(symbol, timeframe, start_ms, end_ms)
    merged = (
        fetched
        if existing.empty
        else pd.concat([existing, fetched], ignore_index=True)
        .sort_values("timestamp")
        .drop_duplicates("timestamp", keep="last")
    )
    current_open = pd.Timestamp(datetime.now(timezone.utc)).floor("1h").tz_localize(None)
    merged = merged[pd.to_datetime(merged["timestamp"]) < current_open].reset_index(drop=True)
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    if merged.empty or merged[required].isna().any().any():
        raise RuntimeError("spot historical validation failed")
    if not dry_run:
        tmp = path.with_suffix(f".{time.time_ns()}.tmp.parquet")
        try:
            merged.to_parquet(tmp, index=False)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return {
        "symbol": symbol.upper(),
        "rows": int(len(merged)),
        "fetched_rows": int(len(fetched)),
        "start": pd.Timestamp(merged["timestamp"].min()).isoformat(),
        "end": pd.Timestamp(merged["timestamp"].max()).isoformat(),
        "path": str(path),
        "dry_run": dry_run,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--days", type=int, default=900)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    report = update_symbol(
        args.symbol,
        timeframe=args.timeframe,
        days=args.days,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
