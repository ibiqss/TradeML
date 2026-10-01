"""Backfill provider-native 15m history for market-eligible catalyst tickers."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from datetime import date
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qsl, urlencode, urlsplit

import pandas as pd
from dotenv import load_dotenv

from analysis.equity_research.adapters.massive_client import MassiveClient, MassiveRequestError
from analysis.equity_research.catalyst_intraday_backfill import download_all_splits
from analysis.equity_research.datasets.canonical_market import apply_split_adjustments, canonicalize_massive_window
from analysis.equity_research.evidence import artifact_metadata, sha256_bytes, sha256_file, stable_json_bytes, write_json
from analysis.equity_research.xnys import expected_regular_minutes, session_offset


SCHEMA_VERSION = "equity_catalyst_provider_15m_backfill_v1"


def _load_or_fetch_15m(
    client: MassiveClient,
    *,
    ticker: str,
    start: str,
    end: str,
    raw_path: Path,
) -> tuple[list[dict[str, Any]], str, bool]:
    if raw_path.exists():
        with gzip.open(raw_path, "rb") as handle:
            raw = handle.read()
        payload = json.loads(raw)
        return list(payload.get("results", [])), sha256_bytes(raw), True
    path = f"/v2/aggs/ticker/{ticker}/range/15/minute/{start}/{end}"
    payload = client.get_json(path, params={"adjusted": "false", "sort": "asc", "limit": 50000})
    rows = payload.get("results", [])
    if not isinstance(rows, list):
        raise MassiveRequestError(f"Massive returned invalid 15m results for {ticker}")
    combined = list(rows)
    pages = 1
    next_url = payload.get("next_url")
    while next_url:
        parsed = urlsplit(str(next_url))
        query = urlencode([(key, value) for key, value in parse_qsl(parsed.query) if key.lower() != "apikey"])
        next_path = parsed.path + (f"?{query}" if query else "")
        next_payload = client.get_json(next_path)
        page_rows = next_payload.get("results", [])
        if not isinstance(page_rows, list):
            raise MassiveRequestError(f"Massive returned invalid paginated 15m results for {ticker}")
        combined.extend(page_rows)
        next_url = next_payload.get("next_url")
        pages += 1
    persisted = {"status": payload.get("status", "OK"), "results": combined, "page_count": pages}
    raw = stable_json_bytes(persisted)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("wb") as handle:
        with gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as zipped:
            zipped.write(raw)
    return combined, sha256_bytes(raw), False


def _coverage(events: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    regular = bars.loc[bars["session"] == "regular"].copy()
    local = regular["timestamp_utc"].dt.tz_convert("America/New_York")
    regular["session_date"] = local.dt.date.astype(str)
    regular["local_time"] = local.dt.strftime("%H:%M")
    counts = regular.groupby(["symbol_as_of_bar", "session_date"]).size().to_dict()
    opening_keys = set(
        zip(
            regular.loc[regular["local_time"] == "09:30", "symbol_as_of_bar"].astype(str),
            regular.loc[regular["local_time"] == "09:30", "session_date"].astype(str),
        )
    )
    rows: list[dict[str, Any]] = []
    for event in events.to_dict("records"):
        ticker = str(event["ticker"]).upper()
        decision = str(event["decision_session"])
        expected = expected_regular_minutes(decision) // 15
        d0 = int(counts.get((ticker, decision), 0))
        prior_days = [session_offset(decision, offset).date().isoformat() for offset in range(-20, 0)]
        prior_openings = sum((ticker, day) in opening_keys for day in prior_days)
        complete = d0 == expected and prior_openings == 20
        rows.append({
            "event_candidate_id": event["event_candidate_id"],
            "ticker": ticker,
            "decision_session": decision,
            "d0_regular_15m_bars": d0,
            "d0_expected_regular_15m_bars": expected,
            "prior_20_opening_15m_bars": prior_openings,
            "intraday_coverage_status": "COMPLETE" if complete else "INCOMPLETE",
            "missing_data_reason": None if complete else (
                "INCOMPLETE_D0_15M_PATH" if d0 != expected else "INCOMPLETE_PRIOR_20_OPENING_BARS"
            ),
            "schema_version": SCHEMA_VERSION,
            "promotion_allowed": False,
        })
    return pd.DataFrame(rows)


def run_backfill(
    client: MassiveClient,
    *,
    eligible_events_path: Path,
    history_start: date,
    history_end: date,
    output_root: Path,
    max_tickers: int,
) -> dict[str, Any]:
    source_events = pd.read_parquet(eligible_events_path)
    events = source_events.loc[source_events["eligible_for_path_study"]].copy()
    events = events.drop_duplicates("event_candidate_id", keep="last")
    tickers = sorted(set(events["ticker"].astype(str).str.upper()) | {"SPY"})
    raw_root = output_root / "raw" / "bars_15m"
    raw_path = lambda ticker: raw_root / ticker.replace("/", "_") / f"{history_start}_{history_end}.json.gz"
    pending = [ticker for ticker in tickers if not raw_path(ticker).exists()]
    selected = pending[:max(0, max_tickers)]
    failures: list[dict[str, str]] = []
    for ticker in selected:
        try:
            _load_or_fetch_15m(
                client, ticker=ticker, start=history_start.isoformat(), end=history_end.isoformat(),
                raw_path=raw_path(ticker),
            )
        except (MassiveRequestError, OSError, ValueError) as exc:
            failures.append({"ticker": ticker, "reason": type(exc).__name__})
    completed = sum(raw_path(ticker).exists() for ticker in tickers)
    remaining = len(tickers) - completed
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={
                "history_start": history_start.isoformat(), "history_end": history_end.isoformat(),
                "bar_granularity": "provider_native_15m", "max_calls_per_minute": 5,
            },
            source_paths=[eligible_events_path],
        ),
        "status": "COMPLETE" if remaining == 0 and not failures else "PARTIAL_RESUMABLE",
        "eligible_events": len(events), "planned_tickers_including_spy": len(tickers),
        "tickers_attempted_this_run": len(selected), "tickers_completed": completed,
        "tickers_remaining": remaining, "failures": failures,
        "promotion_allowed": False,
    }
    checkpoint_path = output_root / "catalyst_15m_backfill_checkpoint.json"
    write_json(checkpoint_path, report)
    if remaining or failures:
        report["report_path"] = str(checkpoint_path)
        return report

    frames: list[pd.DataFrame] = []
    for ticker in tickers:
        rows, _, _ = _load_or_fetch_15m(
            client, ticker=ticker, start=history_start.isoformat(), end=history_end.isoformat(),
            raw_path=raw_path(ticker),
        )
        if rows:
            frame = canonicalize_massive_window(
                ticker, rows, security_id="ETF_SPY" if ticker == "SPY" else ticker
            )
            frame["feed"] = "US_STOCKS_SIP_AGGREGATES_PROVIDER_15M"
            frames.append(frame)
    bars = pd.concat(frames, ignore_index=True)
    bars = bars.sort_values(["security_id", "timestamp_utc"], kind="stable")
    bars = bars.drop_duplicates(["security_id", "timestamp_utc"], keep="first").reset_index(drop=True)
    split_frame, split_cache_hit = download_all_splits(
        client,
        start=history_start.isoformat(), end=history_end.isoformat(),
        raw_path=output_root / "raw" / "corporate_actions" / "all_splits.json.gz",
    )
    if split_frame.empty:
        splits = pd.DataFrame(columns=["security_id", "execution_date", "split_from", "split_to"])
    else:
        split_frame["ticker"] = split_frame["ticker"].astype(str).str.upper()
        split_frame = split_frame.loc[split_frame["ticker"].isin(set(tickers))].copy()
        splits = split_frame.rename(columns={"ticker": "security_id"})
        splits.loc[splits["security_id"] == "SPY", "security_id"] = "ETF_SPY"
    adjusted = apply_split_adjustments(bars, splits)
    adjusted["schema_version"] = SCHEMA_VERSION
    adjusted["promotion_allowed"] = False
    coverage = _coverage(events, adjusted)
    canonical_root = output_root / "canonical"
    canonical_root.mkdir(parents=True, exist_ok=True)
    bars_path = canonical_root / "catalyst_provider_15m.parquet"
    splits_path = canonical_root / "catalyst_splits.parquet"
    coverage_path = output_root / "catalyst_15m_coverage.parquet"
    adjusted.to_parquet(bars_path, index=False)
    splits.to_parquet(splits_path, index=False)
    coverage.to_parquet(coverage_path, index=False)
    complete_events = int(coverage["intraday_coverage_status"].eq("COMPLETE").sum())
    report.update({
        "status": "COMPLETE",
        "bars_15m_rows": len(adjusted), "split_rows": len(splits),
        "split_cache_hit": split_cache_hit,
        "coverage_complete_events": complete_events,
        "coverage_complete_rate": complete_events / len(coverage) if len(coverage) else 0.0,
        "outputs": {
            "bars_15m": str(bars_path), "splits": str(splits_path), "coverage": str(coverage_path),
        },
        "output_hashes": {
            "bars_15m": sha256_file(bars_path), "coverage": sha256_file(coverage_path),
        },
        "promotion_allowed": False,
    })
    report_path = output_root / "catalyst_15m_backfill_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eligible-events", type=Path,
        default=Path("data/equity_research/catalyst_market_eligibility/catalyst_market_eligible_events.parquet"),
    )
    parser.add_argument("--history-start", type=date.fromisoformat, required=True)
    parser.add_argument("--history-end", type=date.fromisoformat, required=True)
    parser.add_argument("--max-tickers", type=int, default=100)
    parser.add_argument(
        "--output-root", type=Path, default=Path("data/equity_research/catalyst_15m")
    )
    parser.add_argument("--min-interval-seconds", type=float, default=12.1)
    args = parser.parse_args()
    load_dotenv()
    api_key = os.getenv("MASSIVE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("MASSIVE_API_KEY is missing from the environment or .env")
    report = run_backfill(
        MassiveClient(api_key, min_interval_seconds=args.min_interval_seconds),
        eligible_events_path=args.eligible_events,
        history_start=args.history_start,
        history_end=args.history_end,
        output_root=args.output_root,
        max_tickers=args.max_tickers,
    )
    print(json.dumps({
        "status": report["status"], "tickers_completed": report["tickers_completed"],
        "tickers_remaining": report["tickers_remaining"], "report": report["report_path"],
    }, indent=2))
    return 0 if not report.get("failures") else 1


if __name__ == "__main__":
    raise SystemExit(main())
