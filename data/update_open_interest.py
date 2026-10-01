# -*- coding: utf-8 -*-
"""Fetch Binance Futures open-interest history for the recent research window.

Binance exposes this endpoint only as a short public history.  The output is
kept separate from the long-history futures-context contract so missing OI
cannot silently look like a full-history feature.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


ENDPOINT = "https://fapi.binance.com/futures/data/openInterestHist"
OUTPUT_DIR = Path("data/futures_context")
DEFAULT_SYMBOLS = ("SOL", "BTC", "ETH")


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def _request(symbol: str, start_ms: int, end_ms: int, *, period: str, limit: int = 500) -> list[dict]:
    query = urlencode(
        {
            "symbol": f"{symbol.upper()}USDT",
            "period": period,
            "limit": limit,
            "startTime": start_ms,
            "endTime": end_ms,
        }
    )
    request = Request(f"{ENDPOINT}?{query}", headers={"User-Agent": "TradeBOTU/1.0"})
    with urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, list):
        raise RuntimeError(f"Unexpected Binance OI response for {symbol}: {payload}")
    return payload


def fetch(symbol: str, days: int = 30, period: str = "1h") -> pd.DataFrame:
    requested_end_ms = _now_ms()
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    rows: list[dict] = []
    # Binance caps this endpoint at 500 rows and may ignore a forward cursor
    # when the result would exceed the public window. Page backwards from the
    # latest closed observation instead.
    cursor_end = requested_end_ms
    while cursor_end >= start_ms:
        batch = _request(symbol, start_ms, cursor_end, period=period)
        if not batch:
            break
        rows.extend(batch)
        timestamps = [int(item["timestamp"]) for item in batch if "timestamp" in item]
        if not timestamps:
            break
        next_cursor_end = min(timestamps) - 1
        if next_cursor_end >= cursor_end:
            break
        cursor_end = next_cursor_end
        if len(batch) < 500:
            break
        time.sleep(0.15)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["timestamp", "symbol", "sum_open_interest", "sum_open_interest_value"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True).dt.tz_localize(None)
    frame["symbol"] = symbol.upper()
    for col in ("sumOpenInterest", "sumOpenInterestValue", "CMCCirculatingSupply"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.rename(
        columns={
            "sumOpenInterest": "sum_open_interest",
            "sumOpenInterestValue": "sum_open_interest_value",
            "CMCCirculatingSupply": "cmc_circulating_supply",
        }
    )
    return frame.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch recent Binance Futures open interest")
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--period", choices=("5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"), default="1h")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {"days_requested": args.days, "period": args.period, "symbols": {}, "generated_at_utc": datetime.now(timezone.utc).isoformat()}
    for symbol in args.symbols:
        frame = fetch(symbol, days=args.days, period=args.period)
        path = output_dir / f"{symbol.upper()}USDT_open_interest_{args.period}.parquet"
        frame.to_parquet(path, index=False)
        report["symbols"][symbol.upper()] = {
            "rows": int(len(frame)),
            "start": frame["timestamp"].min().isoformat() if not frame.empty else None,
            "end": frame["timestamp"].max().isoformat() if not frame.empty else None,
            "path": str(path),
        }
        print(f"{symbol.upper()}: rows={len(frame)} start={report['symbols'][symbol.upper()]['start']} end={report['symbols'][symbol.upper()]['end']}")
    report_path = Path(f"analysis/reports/open_interest_backfill_{args.days}d_{args.period}_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
