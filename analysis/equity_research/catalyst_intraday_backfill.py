"""Backfill event-focused 1m windows and derive 15m catalyst views."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pandas as pd
from dotenv import load_dotenv

from analysis.equity_research.adapters.massive_client import MassiveClient, MassiveRequestError
from analysis.equity_research.catalyst_universe import _load_or_fetch, _next_request
from analysis.equity_research.datasets.canonical_market import (
    aggregate_regular_15m,
    apply_split_adjustments,
    canonicalize_massive_window,
)
from analysis.equity_research.evidence import artifact_metadata, sha256_file, stable_json_bytes, write_json
from analysis.equity_research.event_window_backfill import _load_or_fetch as load_or_fetch_minutes
from analysis.equity_research.xnys import expected_regular_minutes, session_offset


SCHEMA_VERSION = "equity_catalyst_intraday_backfill_v1"


def build_segments(events: pd.DataFrame, max_calendar_days: int = 45) -> list[dict[str, Any]]:
    intervals: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in events.to_dict("records"):
        decision = pd.Timestamp(row["decision_session"])
        intervals[str(row["ticker"]).upper()].append({
            "start": session_offset(decision, -20).date().isoformat(),
            "end": decision.date().isoformat(),
            "event_ids": {str(row["event_candidate_id"])},
        })
    segments: list[dict[str, Any]] = []
    for ticker, rows in sorted(intervals.items()):
        rows.sort(key=lambda row: (row["start"], row["end"]))
        current = dict(rows[0])
        current["event_ids"] = set(current["event_ids"])
        for row in rows[1:]:
            merged_end = max(current["end"], row["end"])
            merged_span = (pd.Timestamp(merged_end) - pd.Timestamp(current["start"])).days + 1
            touches = pd.Timestamp(row["start"]) <= pd.Timestamp(current["end"]) + pd.Timedelta(days=1)
            if touches and merged_span <= max_calendar_days:
                current["end"] = merged_end
                current["event_ids"].update(row["event_ids"])
            else:
                segments.append({"ticker": ticker, **current})
                current = dict(row)
                current["event_ids"] = set(current["event_ids"])
        segments.append({"ticker": ticker, **current})
    for segment in segments:
        segment["event_ids"] = sorted(segment["event_ids"])
        segment["segment_id"] = f"{segment['ticker']}__{segment['start']}__{segment['end']}"
    return sorted(segments, key=lambda row: (row["start"], row["ticker"], row["end"]))


def _raw_path(raw_root: Path, segment: dict[str, Any]) -> Path:
    safe_ticker = str(segment["ticker"]).replace("/", "_").replace("\\", "_")
    return raw_root / "minutes" / safe_ticker / f"{segment['start']}_{segment['end']}.json.gz"


def _load_cached_rows(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rb") as handle:
        payload = json.loads(handle.read().decode("utf-8"))
    rows = payload.get("results", []) if isinstance(payload, dict) else []
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def download_all_splits(
    client: MassiveClient,
    *,
    start: str,
    end: str,
    raw_path: Path,
) -> tuple[pd.DataFrame, bool]:
    def fetch() -> dict[str, Any]:
        path = "/v3/reference/splits"
        params: dict[str, Any] = {
            "execution_date.gte": start, "execution_date.lte": end,
            "sort": "execution_date", "order": "asc", "limit": 1000,
        }
        all_rows: list[dict[str, Any]] = []
        pages = 0
        while True:
            payload = client.get_json(path, params=params)
            rows = payload.get("results", [])
            if not isinstance(rows, list):
                raise MassiveRequestError("Massive returned invalid global split results")
            all_rows.extend(row for row in rows if isinstance(row, dict))
            pages += 1
            next_url = payload.get("next_url")
            if not next_url:
                break
            path, params = _next_request(str(next_url))
        return {"status": "OK", "results": all_rows, "page_count": pages}

    payload, cache_hit = _load_or_fetch(raw_path, fetch)
    frame = pd.DataFrame(payload.get("results", []))
    return frame, cache_hit


def _coverage(events: pd.DataFrame, minutes: pd.DataFrame, bars_15m: pd.DataFrame) -> pd.DataFrame:
    regular = minutes.loc[minutes["session"] == "regular"].copy()
    regular["session_date"] = regular["timestamp_utc"].dt.tz_convert("America/New_York").dt.date.astype(str)
    minute_counts = regular.groupby(["symbol_as_of_bar", "session_date"]).size().to_dict()
    first_bars = bars_15m.copy()
    local = first_bars["timestamp_utc"].dt.tz_convert("America/New_York")
    first_bars["session_date"] = local.dt.date.astype(str)
    first_bars["local_time"] = local.dt.strftime("%H:%M")
    opening_keys = set(
        zip(
            first_bars.loc[first_bars["local_time"] == "09:30", "symbol_as_of_bar"].astype(str),
            first_bars.loc[first_bars["local_time"] == "09:30", "session_date"].astype(str),
        )
    )
    rows: list[dict[str, Any]] = []
    for event in events.to_dict("records"):
        ticker = str(event["ticker"]).upper()
        decision = str(event["decision_session"])
        prior = [session_offset(decision, offset).date().isoformat() for offset in range(-20, 0)]
        prior_openings = sum((ticker, day) in opening_keys for day in prior)
        d0_count = int(minute_counts.get((ticker, decision), 0))
        expected = expected_regular_minutes(decision)
        complete = d0_count >= int(expected * 0.98) and prior_openings == 20
        rows.append({
            "event_candidate_id": event["event_candidate_id"],
            "ticker": ticker,
            "decision_session": decision,
            "d0_regular_minutes": d0_count,
            "d0_expected_regular_minutes": expected,
            "prior_20_opening_15m_bars": prior_openings,
            "intraday_coverage_status": "COMPLETE" if complete else "INCOMPLETE",
            "missing_data_reason": None if complete else (
                "INCOMPLETE_D0_REGULAR_PATH" if d0_count < int(expected * 0.98)
                else "INCOMPLETE_PRIOR_20_OPENING_BARS"
            ),
            "schema_version": SCHEMA_VERSION,
            "promotion_allowed": False,
        })
    return pd.DataFrame(rows)


def run_backfill(
    client: MassiveClient,
    *,
    eligible_events_path: Path,
    output_root: Path,
    history_start: date,
    history_end: date,
    max_segments: int,
) -> dict[str, Any]:
    all_events = pd.read_parquet(eligible_events_path)
    events = all_events.loc[all_events["eligible_for_path_study"]].copy()
    events = events.drop_duplicates("event_candidate_id", keep="last")
    segments = build_segments(events)
    raw_root = output_root / "raw"
    pending = [segment for segment in segments if not _raw_path(raw_root, segment).exists()]
    selected = pending[:max(0, max_segments)]
    failures: list[dict[str, Any]] = []
    for segment in selected:
        path = _raw_path(raw_root, segment)
        try:
            load_or_fetch_minutes(
                client,
                symbol=segment["ticker"],
                start=segment["start"],
                end=segment["end"],
                raw_path=path,
            )
        except (MassiveRequestError, OSError, ValueError) as exc:
            failures.append({
                "segment_id": segment["segment_id"], "reason": type(exc).__name__,
            })
    completed = sum(_raw_path(raw_root, segment).exists() for segment in segments)
    remaining = len(segments) - completed
    checkpoint = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={
                "history_start": history_start.isoformat(), "history_end": history_end.isoformat(),
                "lookback_sessions": 20, "max_segment_calendar_days": 45,
            },
            source_paths=[eligible_events_path],
        ),
        "status": "COMPLETE" if remaining == 0 else "PARTIAL_RESUMABLE",
        "eligible_events": len(events), "planned_segments": len(segments),
        "segments_attempted_this_run": len(selected), "segments_completed": completed,
        "segments_remaining": remaining, "failures": failures,
        "promotion_allowed": False,
    }
    checkpoint_path = output_root / "intraday_backfill_checkpoint.json"
    write_json(checkpoint_path, checkpoint)
    if remaining or failures:
        checkpoint["report_path"] = str(checkpoint_path)
        return checkpoint

    minute_frames: list[pd.DataFrame] = []
    for segment in segments:
        rows = _load_cached_rows(_raw_path(raw_root, segment))
        if rows:
            minute_frames.append(
                canonicalize_massive_window(
                    segment["ticker"], rows, security_id=segment["ticker"]
                )
            )
    # SPY is downloaded once for the entire accessible history and paginated by
    # the existing raw loader. It is context, not an event candidate.
    spy_path = raw_root / "minutes" / "SPY" / f"{history_start}_{history_end}.json.gz"
    spy_rows, _, _ = load_or_fetch_minutes(
        client, symbol="SPY", start=history_start.isoformat(), end=history_end.isoformat(), raw_path=spy_path
    )
    minute_frames.append(canonicalize_massive_window("SPY", spy_rows, security_id="ETF_SPY"))
    minutes = pd.concat(minute_frames, ignore_index=True)
    minutes = minutes.sort_values(["security_id", "timestamp_utc"], kind="stable")
    minutes = minutes.drop_duplicates(["security_id", "timestamp_utc"], keep="first").reset_index(drop=True)

    split_frame, split_cache_hit = download_all_splits(
        client,
        start=history_start.isoformat(), end=history_end.isoformat(),
        raw_path=raw_root / "corporate_actions" / "all_splits.json.gz",
    )
    tickers = set(events["ticker"].astype(str).str.upper()) | {"SPY"}
    if split_frame.empty:
        splits = pd.DataFrame(columns=["security_id", "execution_date", "split_from", "split_to"])
    else:
        split_frame["ticker"] = split_frame["ticker"].astype(str).str.upper()
        split_frame = split_frame.loc[split_frame["ticker"].isin(tickers)].copy()
        splits = split_frame.rename(columns={"ticker": "security_id"})
        splits.loc[splits["security_id"] == "SPY", "security_id"] = "ETF_SPY"
    adjusted = apply_split_adjustments(minutes, splits)
    bars_15m = aggregate_regular_15m(adjusted)
    coverage = _coverage(events, adjusted, bars_15m)

    canonical_root = output_root / "canonical"
    canonical_root.mkdir(parents=True, exist_ok=True)
    minute_path = canonical_root / "catalyst_event_windows_1m.parquet"
    bars_path = canonical_root / "catalyst_event_windows_15m.parquet"
    split_path = canonical_root / "catalyst_splits.parquet"
    coverage_path = output_root / "catalyst_intraday_coverage.parquet"
    adjusted.to_parquet(minute_path, index=False)
    bars_15m.to_parquet(bars_path, index=False)
    splits.to_parquet(split_path, index=False)
    coverage.to_parquet(coverage_path, index=False)
    complete = int(coverage["intraday_coverage_status"].eq("COMPLETE").sum())
    report = {
        **checkpoint,
        "status": "COMPLETE",
        "minute_rows": len(adjusted), "bars_15m_rows": len(bars_15m),
        "coverage_complete_events": complete,
        "coverage_complete_rate": complete / len(coverage) if len(coverage) else 0.0,
        "split_rows": len(splits), "split_cache_hit": split_cache_hit,
        "outputs": {
            "minutes_1m": str(minute_path), "bars_15m": str(bars_path),
            "splits": str(split_path), "coverage": str(coverage_path),
        },
        "output_hashes": {
            "minutes_1m": sha256_file(minute_path), "bars_15m": sha256_file(bars_path),
            "coverage": sha256_file(coverage_path),
        },
        "promotion_allowed": False,
    }
    report_path = output_root / "catalyst_intraday_backfill_report.json"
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
    parser.add_argument("--max-segments", type=int, default=100)
    parser.add_argument(
        "--output-root", type=Path, default=Path("data/equity_research/catalyst_intraday")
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
        output_root=args.output_root,
        history_start=args.history_start,
        history_end=args.history_end,
        max_segments=args.max_segments,
    )
    print(json.dumps({
        "status": report["status"], "segments_completed": report["segments_completed"],
        "segments_remaining": report["segments_remaining"],
        "report": report["report_path"],
    }, indent=2))
    return 0 if not report.get("failures") else 1


if __name__ == "__main__":
    raise SystemExit(main())
