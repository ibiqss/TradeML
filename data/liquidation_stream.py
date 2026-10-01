# -*- coding: utf-8 -*-
"""Convert durable Binance ``forceOrder`` snapshots into causal sparse bars.

Binance's public stream publishes only the latest forced order per symbol in a
1000 ms window.  These outputs are therefore useful observed-event features,
not a complete liquidation tape.  Missing bars remain missing unless a
separate uptime record proves the stream was continuously observed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.microstructure import atomic_write_parquet, normalize_symbol


QUALITY = "BINANCE_FORCE_ORDER_LATEST_PER_SYMBOL_1000MS"
BAR_COLUMNS = [
    "timestamp",
    "symbol",
    "force_order_event_count",
    "long_liquidation_event_count",
    "short_liquidation_event_count",
    "long_liquidation_quote",
    "short_liquidation_quote",
    "liquidation_total_quote",
    "liquidation_net_quote",
    "liquidation_max_event_quote",
    "source_quality",
]


def _event_id(record: dict[str, Any]) -> str:
    existing = record.get("event_id")
    if existing:
        return str(existing)
    payload = json.dumps(
        record.get("payload", record),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def normalize_force_order_record(record: dict[str, Any]) -> dict[str, Any] | None:
    payload = record.get("payload", record)
    if not isinstance(payload, dict):
        return None
    order = payload.get("o")
    if not isinstance(order, dict):
        order = payload
    symbol = order.get("s") or payload.get("s") or payload.get("symbol")
    side = str(order.get("S") or order.get("side") or "").upper()
    raw_time = order.get("T") or payload.get("E") or payload.get("T")
    if not symbol or side not in {"BUY", "SELL"} or raw_time is None:
        return None
    timestamp = pd.to_datetime(raw_time, unit="ms", errors="coerce", utc=True)
    if pd.isna(timestamp):
        timestamp = pd.to_datetime(raw_time, errors="coerce", utc=True)
    if pd.isna(timestamp):
        return None
    quantity = pd.to_numeric(
        order.get("z") or order.get("q") or order.get("origQty"), errors="coerce"
    )
    price = pd.to_numeric(
        order.get("ap") or order.get("p") or order.get("averagePrice"), errors="coerce"
    )
    if pd.isna(quantity) or pd.isna(price) or float(quantity) <= 0 or float(price) <= 0:
        return None
    # A forced SELL closes a long; a forced BUY closes a short.
    liquidation_side = "LONG" if side == "SELL" else "SHORT"
    return {
        "event_id": _event_id(record),
        "timestamp": timestamp.tz_convert(None),
        "symbol": normalize_symbol(str(symbol).replace("USDT", "")),
        "order_side": side,
        "liquidation_side": liquidation_side,
        "quote_value": float(quantity) * float(price),
    }


def aggregate_force_orders(
    records: Iterable[dict[str, Any]], *, symbol: str, timeframe: str = "5m"
) -> pd.DataFrame:
    symbol_key = normalize_symbol(symbol)
    normalized = [normalize_force_order_record(record) for record in records]
    normalized = [row for row in normalized if row and row["symbol"] == symbol_key]
    if not normalized:
        return pd.DataFrame(columns=BAR_COLUMNS)
    events = pd.DataFrame(normalized).drop_duplicates("event_id", keep="last")
    frequency = {"5m": "5min", "1m": "1min"}.get(
        str(timeframe).lower(), str(timeframe).lower()
    )
    events["bar_timestamp"] = pd.to_datetime(events["timestamp"]).dt.floor(frequency)
    events["long_quote"] = events["quote_value"].where(
        events["liquidation_side"].eq("LONG"), 0.0
    )
    events["short_quote"] = events["quote_value"].where(
        events["liquidation_side"].eq("SHORT"), 0.0
    )
    events["long_count"] = events["liquidation_side"].eq("LONG").astype(int)
    events["short_count"] = events["liquidation_side"].eq("SHORT").astype(int)
    grouped = events.groupby("bar_timestamp", sort=True)
    out = grouped.agg(
        force_order_event_count=("event_id", "count"),
        long_liquidation_event_count=("long_count", "sum"),
        short_liquidation_event_count=("short_count", "sum"),
        long_liquidation_quote=("long_quote", "sum"),
        short_liquidation_quote=("short_quote", "sum"),
        liquidation_max_event_quote=("quote_value", "max"),
    ).reset_index().rename(columns={"bar_timestamp": "timestamp"})
    out["symbol"] = symbol_key
    out["liquidation_total_quote"] = (
        out["long_liquidation_quote"] + out["short_liquidation_quote"]
    )
    out["liquidation_net_quote"] = (
        out["short_liquidation_quote"] - out["long_liquidation_quote"]
    )
    out["source_quality"] = QUALITY
    return out[BAR_COLUMNS]


def read_force_order_archive(
    archive_root: str | Path, *, symbol: str
) -> list[dict[str, Any]]:
    root = Path(archive_root) / "forceOrder"
    symbol_key = normalize_symbol(symbol)
    paths = list((root / symbol_key).glob("*.jsonl"))
    # Compatibility with the former non-symbol-scoped archive layout.
    paths.extend(root.glob("*.jsonl"))
    records: list[dict[str, Any]] = []
    for path in sorted(set(paths)):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                records.append(item)
    return records


def build_force_order_context(
    *,
    archive_root: str | Path,
    output_root: str | Path,
    symbol: str,
    timeframe: str,
) -> dict[str, Any]:
    records = read_force_order_archive(archive_root, symbol=symbol)
    bars = aggregate_force_orders(records, symbol=symbol, timeframe=timeframe)
    target = Path(output_root) / f"{normalize_symbol(symbol)}_force_order_{timeframe}.parquet"
    if not bars.empty:
        atomic_write_parquet(bars, target)
    return {
        "symbol": normalize_symbol(symbol),
        "timeframe": timeframe,
        "input_records": len(records),
        "event_bars": int(len(bars)),
        "output_path": str(target),
        "source_quality": QUALITY,
        "missing_bar_semantics": "UNKNOWN_UNLESS_STREAM_UPTIME_PROVES_OBSERVATION",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--timeframe", choices=("5m", "1h"), default="5m")
    parser.add_argument("--archive-root", default="data/stream_archive")
    parser.add_argument("--output-root", default="data/liquidation_stream_context")
    args = parser.parse_args()
    print(
        json.dumps(
            build_force_order_context(
                archive_root=args.archive_root,
                output_root=args.output_root,
                symbol=args.symbol,
                timeframe=args.timeframe,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
