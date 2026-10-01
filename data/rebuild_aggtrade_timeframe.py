# -*- coding: utf-8 -*-
"""Rebuild wider aggTrade partitions from an existing compact lower timeframe."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.microstructure import (  # noqa: E402
    aggtrade_output_path,
    aggtrade_partition_path,
    atomic_write_parquet,
    coverage_report,
    normalize_symbol,
    read_aggtrade_table,
    resample_aggtrade_bars,
    validate_aggtrade_frame,
)
from data.update_aggtrades import (  # noqa: E402
    build_from_partitions,
    default_context_dir,
    normalize_market,
)


def rebuild_aggtrade_timeframe(
    symbol: str,
    *,
    market: str = "futures",
    source_timeframe: str = "5m",
    target_timeframe: str = "1h",
    context_dir: str | Path | None = None,
) -> dict[str, object]:
    market_key = normalize_market(market)
    symbol_key = normalize_symbol(symbol)
    root = Path(context_dir) if context_dir else default_context_dir(market_key)
    source_path = aggtrade_output_path(
        symbol_key, timeframe=source_timeframe, context_dir=root
    )
    source = read_aggtrade_table(source_path, symbol=symbol_key)
    if source.empty:
        raise FileNotFoundError(f"missing or empty source aggTrade table: {source_path}")

    rebuilt = resample_aggtrade_bars(
        source, symbol=symbol_key, timeframe=target_timeframe
    )
    validation_errors = validate_aggtrade_frame(rebuilt)
    if validation_errors:
        raise ValueError(f"invalid rebuilt aggTrade frame: {validation_errors}")

    timestamps = pd.to_datetime(rebuilt["timestamp"], errors="coerce")
    day_keys = timestamps.dt.strftime("%Y-%m-%d")
    partition_count = 0
    for day, frame in rebuilt.groupby(day_keys, sort=True):
        if not day:
            continue
        target = aggtrade_partition_path(
            symbol_key,
            day,
            timeframe=target_timeframe,
            context_dir=root,
        )
        atomic_write_parquet(frame.reset_index(drop=True), target)
        partition_count += 1

    # Canonical output must include every historical target partition, not
    # only the lower-timeframe window rebuilt in this invocation.
    canonical = build_from_partitions(
        symbol_key,
        None,
        context_dir=root,
        timeframe=target_timeframe,
    )
    canonical_errors = validate_aggtrade_frame(canonical)
    if canonical_errors:
        raise ValueError(f"invalid canonical aggTrade frame: {canonical_errors}")
    output_path = aggtrade_output_path(
        symbol_key, timeframe=target_timeframe, context_dir=root
    )
    atomic_write_parquet(canonical, output_path)
    return {
        "symbol": symbol_key,
        "market": market_key,
        "source_timeframe": source_timeframe,
        "target_timeframe": target_timeframe,
        "source_path": str(source_path),
        "output_path": str(output_path),
        "partition_count": partition_count,
        "rebuilt_window_coverage": coverage_report(rebuilt),
        "coverage": coverage_report(canonical),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--market", choices=("futures", "spot"), default="futures")
    parser.add_argument("--source-timeframe", default="5m")
    parser.add_argument("--target-timeframe", default="1h")
    parser.add_argument("--context-dir", default="")
    parser.add_argument("--save-report", default="")
    args = parser.parse_args()
    report = rebuild_aggtrade_timeframe(
        args.symbol,
        market=args.market,
        source_timeframe=args.source_timeframe,
        target_timeframe=args.target_timeframe,
        context_dir=args.context_dir or None,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    if args.save_report:
        path = Path(args.save_report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
