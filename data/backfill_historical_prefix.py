# -*- coding: utf-8 -*-
"""Backfill the small prefix gap between canonical 1h and 5m datasets.

The normal historical updater uses a ``days`` window relative to the current
clock time. This helper aligns the first 5m candle to the first 1h candle
without rebuilding the multi-year 5m files again.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.historical_schema import normalize_frame
from data.update_historical import (
    _atomic_write_parquet,
    _direct_rest_klines,
    _raw_to_frame,
    _validate_frame,
)


def backfill_prefix(symbol: str, data_dir: str | Path = "data/historical") -> dict[str, object]:
    root = Path(data_dir)
    key = symbol.upper().replace("USDT", "")
    hourly_path = root / f"{key}USDT_1h.parquet"
    five_path = root / f"{key}USDT_5m.parquet"
    if not hourly_path.exists() or not five_path.exists():
        return {"symbol": key, "status": "MISSING_DATASET"}

    hourly = pd.read_parquet(hourly_path, columns=["timestamp"])
    five = pd.read_parquet(five_path)
    hourly_start = pd.to_datetime(hourly["timestamp"], utc=True).dt.tz_localize(None).min()
    five["timestamp"] = pd.to_datetime(five["timestamp"], utc=True).dt.tz_localize(None)
    five_start = five["timestamp"].min()
    if five_start <= hourly_start:
        return {"symbol": key, "status": "ALREADY_ALIGNED", "start": five_start}

    end = five_start - pd.Timedelta(minutes=5)
    params = {
        "symbol": f"{key}USDT",
        "interval": "5m",
        "startTime": int(hourly_start.timestamp() * 1000),
        "endTime": int(end.timestamp() * 1000 + 5 * 60_000 - 1),
        "limit": 1500,
    }
    raw = _direct_rest_klines(params)
    prefix = normalize_frame(_raw_to_frame(raw))
    prefix = prefix[(prefix["timestamp"] >= hourly_start) & (prefix["timestamp"] <= end)]
    merged = normalize_frame(pd.concat([prefix, five], ignore_index=True))
    errors = _validate_frame(merged, "5m")
    if errors:
        raise RuntimeError(f"{key} prefix backfill validation failed: {errors}")
    _atomic_write_parquet(merged, five_path)
    return {
        "symbol": key,
        "status": "PREFIX_BACKFILLED",
        "added_rows": int(len(merged) - len(five)),
        "start": merged["timestamp"].iloc[0],
        "end": merged["timestamp"].iloc[-1],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--data-dir", default="data/historical")
    args = parser.parse_args()
    for symbol in args.symbols:
        print(backfill_prefix(symbol, args.data_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
