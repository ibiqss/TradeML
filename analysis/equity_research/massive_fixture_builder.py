"""Download a tiny, resumable ten-symbol Massive minute fixture."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from analysis.equity_research.adapters.massive_client import MassiveClient
from analysis.equity_research.datasets.canonical_market import (
    aggregate_regular_15m,
    audit_canonical_minutes,
    canonicalize_massive_minutes,
)


DEFAULT_SYMBOLS = ("AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "JPM", "XOM", "LLY", "WMT")
SCHEMA_VERSION = "massive_free_ten_symbol_fixture_v1"


def _stable_json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _fetch_or_load(
    client: MassiveClient,
    *,
    symbol: str,
    market_date: date,
    raw_path: Path,
) -> tuple[dict[str, Any], str, bool]:
    if raw_path.exists():
        with gzip.open(raw_path, "rb") as handle:
            raw = handle.read()
        return json.loads(raw), hashlib.sha256(raw).hexdigest(), True
    day = market_date.isoformat()
    payload = client.get_json(
        f"/v2/aggs/ticker/{symbol}/range/1/minute/{day}/{day}",
        params={"adjusted": "false", "sort": "asc", "limit": 50000},
    )
    raw = _stable_json_bytes(payload)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw_path, "wb") as handle:
        handle.write(raw)
    return payload, hashlib.sha256(raw).hexdigest(), False


def build_fixture(
    client: MassiveClient,
    *,
    symbols: tuple[str, ...],
    market_date: date,
    output_root: Path,
) -> dict[str, Any]:
    raw_root = output_root / "raw" / market_date.isoformat()
    canonical_frames: list[pd.DataFrame] = []
    source_rows: list[dict[str, Any]] = []
    for symbol in symbols:
        raw_path = raw_root / f"{symbol}.json.gz"
        payload, digest, cache_hit = _fetch_or_load(
            client,
            symbol=symbol,
            market_date=market_date,
            raw_path=raw_path,
        )
        provider_rows = payload.get("results", [])
        if not isinstance(provider_rows, list) or not provider_rows:
            raise ValueError(f"Massive returned no minute rows for {symbol} on {market_date}")
        canonical = canonicalize_massive_minutes(symbol, market_date, provider_rows)
        canonical_frames.append(canonical)
        source_rows.append(
            {
                "symbol": symbol,
                "raw_path": str(raw_path),
                "raw_sha256": digest,
                "raw_rows": int(len(provider_rows)),
                "cache_hit": cache_hit,
            }
        )

    minutes = pd.concat(canonical_frames, ignore_index=True)
    bars_15m = aggregate_regular_15m(minutes)
    audit = audit_canonical_minutes(minutes)
    per_symbol: dict[str, Any] = {}
    for symbol, group in minutes.groupby("symbol_as_of_bar", sort=True):
        per_symbol[str(symbol)] = {
            "rows": int(len(group)),
            "regular_rows": int((group["session"] == "regular").sum()),
            "premarket_rows": int((group["session"] == "premarket").sum()),
            "postmarket_rows": int((group["session"] == "postmarket").sum()),
            "derived_15m_rows": int((bars_15m["symbol_as_of_bar"] == symbol).sum()),
        }

    canonical_root = output_root / "canonical"
    canonical_root.mkdir(parents=True, exist_ok=True)
    minute_path = canonical_root / f"massive_10_symbol_{market_date.isoformat()}_1m.parquet"
    bars_15m_path = canonical_root / f"massive_10_symbol_{market_date.isoformat()}_15m.parquet"
    minutes.to_parquet(minute_path, index=False)
    bars_15m.to_parquet(bars_15m_path, index=False)

    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "market_date": market_date.isoformat(),
        "symbols": list(symbols),
        "fixture_only": True,
        "point_in_time_universe_claimed": False,
        "selection_note": "Present-day liquid names used only for integration testing.",
        "bulk_download_performed": False,
        "paid_feature_used": False,
        "api_key_in_report": False,
        "sources": source_rows,
        "outputs": {"minutes_1m": str(minute_path), "regular_15m": str(bars_15m_path)},
        "audit": audit,
        "per_symbol": per_symbol,
        "overall_status": "PASS"
        if audit["status"] == "PASS" and len(per_symbol) == len(symbols)
        else "FAIL",
        "promotion_allowed": False,
    }
    report_path = output_root / "massive_10_symbol_fixture_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-date", type=date.fromisoformat, required=True)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--output-root", type=Path, default=Path("data/equity_research/fixtures/massive"))
    parser.add_argument("--min-interval-seconds", type=float, default=12.1)
    args = parser.parse_args()
    load_dotenv()
    api_key = os.getenv("MASSIVE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("MASSIVE_API_KEY is missing from the environment or .env")
    symbols = tuple(dict.fromkeys(str(symbol).upper() for symbol in args.symbols))
    client = MassiveClient(api_key, min_interval_seconds=args.min_interval_seconds)
    report = build_fixture(
        client,
        symbols=symbols,
        market_date=args.market_date,
        output_root=args.output_root,
    )
    print(
        json.dumps(
            {
                "overall_status": report["overall_status"],
                "symbols": len(report["symbols"]),
                "rows_1m": report["audit"]["rows"],
                "session_counts": report["audit"]["session_counts"],
                "outputs": report["outputs"],
                "report": report["report_path"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
