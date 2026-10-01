"""Backfill resumable grouped daily history for SEC catalyst candidate tickers."""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from analysis.equity_research.adapters.massive_client import MassiveClient
from analysis.equity_research.catalyst_universe import download_grouped_daily
from analysis.equity_research.evidence import artifact_metadata, sha256_file, write_json
from analysis.equity_research.xnys import sessions_in_range


SCHEMA_VERSION = "equity_catalyst_daily_history_v1"


def canonical_daily(rows: pd.DataFrame, candidate_tickers: set[str]) -> pd.DataFrame:
    work = rows.copy()
    work["ticker"] = work["ticker"].astype(str).str.upper()
    work = work.loc[work["ticker"].isin(candidate_tickers)].copy()
    work["session_date"] = pd.to_datetime(work["session_date"]).dt.date.astype(str)
    for column in ("open", "high", "low", "close", "volume", "vwap", "transactions"):
        if column in work:
            work[column] = pd.to_numeric(work[column], errors="coerce")
    work["dollar_volume"] = work["close"] * work["volume"]
    work = work.sort_values(["ticker", "session_date"], kind="stable")
    work = work.drop_duplicates(["ticker", "session_date"], keep="last")
    work["schema_version"] = SCHEMA_VERSION
    work["adjusted"] = False
    work["promotion_allowed"] = False
    preferred = [
        "schema_version", "ticker", "session_date", "open", "high", "low", "close",
        "volume", "dollar_volume", "vwap", "transactions", "timestamp_ms", "adjusted",
        "promotion_allowed",
    ]
    return work[[column for column in preferred if column in work]].reset_index(drop=True)


def run_backfill(
    client: MassiveClient,
    *,
    candidate_index_path: Path,
    start: date,
    end: date,
    output_root: Path,
    shared_raw_root: Path,
) -> dict[str, Any]:
    candidates = pd.read_parquet(candidate_index_path, columns=["ticker"])
    tickers = set(candidates["ticker"].astype(str).str.upper())
    session_dates = [
        stamp.date().isoformat() for stamp in sessions_in_range(start, end)
    ]
    grouped, meta = download_grouped_daily(
        client,
        session_dates=session_dates,
        raw_root=shared_raw_root,
    )
    daily = canonical_daily(grouped, tickers)
    canonical_root = output_root / "canonical"
    canonical_root.mkdir(parents=True, exist_ok=True)
    output_path = canonical_root / "catalyst_candidate_daily_history.parquet"
    daily.to_parquet(output_path, index=False)
    raw_paths = meta.pop("raw_paths")
    observed_sessions = set(daily["session_date"].unique()) if len(daily) else set()
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={
                "start": start.isoformat(), "end": end.isoformat(),
                "candidate_tickers": len(tickers), "adjusted": False,
            },
            source_paths=[candidate_index_path, *raw_paths],
        ),
        "status": "COMPLETE" if len(observed_sessions) == len(session_dates) else "INCOMPLETE",
        "candidate_tickers": len(tickers),
        "tickers_with_rows": int(daily["ticker"].nunique()) if len(daily) else 0,
        "sessions_requested": len(session_dates),
        "sessions_observed": len(observed_sessions),
        "missing_sessions": sorted(set(session_dates).difference(observed_sessions)),
        "rows": len(daily),
        "download": meta,
        "outputs": {"daily_history": str(output_path)},
        "output_sha256": sha256_file(output_path),
        "interpretation": "Unadjusted daily eligibility data only; not a return or execution dataset.",
        "promotion_allowed": False,
    }
    report_path = output_root / "catalyst_daily_history_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-index", type=Path,
        default=Path("data/equity_research/sec_catalyst_index/canonical/sec_catalyst_candidate_index.parquet"),
    )
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--output-root", type=Path, default=Path("data/equity_research/catalyst_market_history")
    )
    parser.add_argument(
        "--shared-raw-root", type=Path, default=Path("data/equity_research/catalyst_universe/raw")
    )
    parser.add_argument("--min-interval-seconds", type=float, default=12.1)
    args = parser.parse_args()
    load_dotenv()
    api_key = os.getenv("MASSIVE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("MASSIVE_API_KEY is missing from the environment or .env")
    report = run_backfill(
        MassiveClient(api_key, min_interval_seconds=args.min_interval_seconds),
        candidate_index_path=args.candidate_index,
        start=args.start,
        end=args.end,
        output_root=args.output_root,
        shared_raw_root=args.shared_raw_root,
    )
    print(json.dumps({
        "status": report["status"], "rows": report["rows"],
        "tickers": report["tickers_with_rows"], "sessions": report["sessions_observed"],
        "output": report["outputs"]["daily_history"], "report": report["report_path"],
    }, indent=2))
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
