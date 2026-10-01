"""Backfill research-only daily BIST bars from a cache-first free pilot source."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from analysis.bist_research.adapters.yahoo_daily import YahooDailyClient, yahoo_symbol
from analysis.bist_research.calendar.xist import calendar, session_label
from analysis.equity_research.evidence import artifact_metadata, sha256_file, write_json


def _audit(frame: pd.DataFrame) -> dict[str, int]:
    duplicate_count = int(frame.duplicated(["symbol", "session_date"]).sum())
    invalid_ohlc = int(
        (
            (frame["high"] < frame[["open", "close", "low"]].max(axis=1))
            | (frame["low"] > frame[["open", "close", "high"]].min(axis=1))
            | (frame[["open", "high", "low", "close"]] <= 0).any(axis=1)
            | (frame["volume"] < 0)
        ).sum()
    )
    return {"duplicate_key_count": duplicate_count, "invalid_ohlcv_count": invalid_ohlc}


def run_backfill(
    *,
    symbols: list[str],
    start: str,
    end: str,
    output_root: Path,
) -> dict[str, Any]:
    normalized = sorted({symbol.strip().upper().removesuffix(".IS") for symbol in symbols})
    output_root = Path(output_root)
    raw_root = output_root / "raw" / "yahoo_daily"
    canonical_root = output_root / "canonical"
    report_root = output_root / "reports"
    client = YahooDailyClient(raw_root, max_network_requests=len(normalized))
    frames: list[pd.DataFrame] = []
    source_paths: list[Path] = []
    cache_hits = 0
    for symbol in normalized:
        result = client.fetch(symbol, start, end)
        source_paths.append(result.raw_path)
        cache_hits += int(result.cache_hit)
        frame = pd.DataFrame(result.bars)
        if frame.empty:
            continue
        frame.insert(0, "symbol", symbol)
        frame["provider"] = "YAHOO_FINANCE_PUBLIC_CHART_UNOFFICIAL"
        frame["source_sha256"] = result.raw_sha256
        frames.append(frame)
    if not frames:
        raise RuntimeError("daily market backfill returned no bars")
    bars = pd.concat(frames, ignore_index=True).sort_values(["symbol", "session_date"])
    session_flags = bars["session_date"].map(
        lambda value: bool(calendar().is_session(session_label(value)))
    )
    excluded_non_session_rows = bars.loc[
        ~session_flags, ["symbol", "session_date", "volume"]
    ].to_dict("records")
    bars = bars.loc[session_flags].copy()
    audit = _audit(bars)
    if any(audit.values()):
        raise ValueError(f"daily market audit failed: {audit}")
    canonical_root.mkdir(parents=True, exist_ok=True)
    output_path = canonical_root / "daily_bars.parquet"
    bars.to_parquet(output_path, index=False)
    report = artifact_metadata(
        schema_version="bist_daily_market_backfill_v1",
        parameters={
            "symbols": normalized,
            "provider_symbols": [yahoo_symbol(symbol) for symbol in normalized],
            "start": start,
            "end": end,
            "provider_status": "FREE_UNOFFICIAL_PILOT_SOURCE",
        },
        source_paths=source_paths,
    )
    expected_sessions = {
        stamp.date().isoformat()
        for stamp in calendar().sessions_in_range(session_label(start), session_label(end))
    }
    missing_sessions = {
        symbol: sorted(
            expected_sessions
            - set(group["session_date"].astype(str))
        )
        for symbol, group in bars.groupby("symbol")
    }
    report.update(
        {
            "row_count": len(bars),
            "rows_by_symbol": bars.groupby("symbol").size().astype(int).to_dict(),
            "audit": audit,
            "excluded_non_session_rows": excluded_non_session_rows,
            "missing_sessions_by_symbol": missing_sessions,
            "cache_hits": cache_hits,
            "network_fetches": len(normalized) - cache_hits,
            "canonical_path": str(output_path),
            "canonical_sha256": sha256_file(output_path),
            "coverage": {
                symbol: {
                    "first_session": group["session_date"].min(),
                    "last_session": group["session_date"].max(),
                }
                for symbol, group in bars.groupby("symbol")
            },
            "promotion_allowed": False,
        }
    )
    write_json(report_root / "daily_market_backfill_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data/bist_research"))
    args = parser.parse_args()
    report = run_backfill(
        symbols=args.symbols,
        start=args.start,
        end=args.end,
        output_root=args.output_root,
    )
    print(
        json.dumps(
            {
                "row_count": report["row_count"],
                "rows_by_symbol": report["rows_by_symbol"],
                "audit": report["audit"],
                "network_fetches": report["network_fetches"],
                "cache_hits": report["cache_hits"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
