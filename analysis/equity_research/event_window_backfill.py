"""Resumable Massive 1m event-window backfill with XNYS-derived 15m/1D views."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit

import pandas as pd
from dotenv import load_dotenv

from analysis.equity_research.adapters.massive_client import MassiveClient, MassiveRequestError
from analysis.equity_research.datasets.canonical_market import (
    aggregate_regular_1d,
    aggregate_regular_15m,
    audit_canonical_minutes,
    apply_split_adjustments,
    canonicalize_massive_window,
)
from analysis.equity_research.evidence import artifact_metadata, sha256_bytes, stable_json_bytes, write_json
from analysis.equity_research.xnys import expected_regular_minutes, session_offset


SCHEMA_VERSION = "equity_event_window_backfill_v1"
SECTOR_ETF = {
    "AAPL": "XLK", "MSFT": "XLK", "NVDA": "XLK",
    "AMZN": "XLY", "META": "XLC", "GOOGL": "XLC",
    "JPM": "XLF", "XOM": "XLE", "LLY": "XLV", "WMT": "XLP",
}


def merge_overlapping_requests(
    requests: dict[tuple[str, str, str], dict[str, Any]],
    request_events: dict[tuple[str, str, str], set[str]],
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[tuple[str, str, str], set[str]]]:
    """Merge overlapping ranges per asset so context calls stay within free quota."""

    grouped: dict[tuple[str, str], list[tuple[str, str, dict[str, Any], set[str]]]] = defaultdict(list)
    for (asset, start, end), metadata in requests.items():
        role_group = "control_support" if metadata.get("role") == "control_support" else "base"
        grouped[(asset, role_group)].append((start, end, metadata, request_events[(asset, start, end)]))
    merged_requests: dict[tuple[str, str, str], dict[str, Any]] = {}
    merged_events: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for (asset, _role_group), intervals in grouped.items():
        intervals.sort(key=lambda item: (item[0], item[1]))
        current_start, current_end, metadata, event_ids = intervals[0]
        current_events = set(event_ids)
        for start, end, next_metadata, next_events in intervals[1:]:
            if pd.Timestamp(start) <= pd.Timestamp(current_end) + pd.Timedelta(days=1):
                current_end = max(current_end, end)
                current_events.update(next_events)
                continue
            key = (asset, current_start, current_end)
            merged_requests[key] = metadata
            merged_events[key] = current_events
            current_start, current_end, metadata = start, end, next_metadata
            current_events = set(next_events)
        key = (asset, current_start, current_end)
        merged_requests[key] = metadata
        merged_events[key] = current_events
    return merged_requests, merged_events


def _load_or_fetch(
    client: MassiveClient,
    *,
    symbol: str,
    start: str,
    end: str,
    raw_path: Path,
) -> tuple[list[dict[str, Any]], str, bool]:
    if raw_path.exists():
        with gzip.open(raw_path, "rb") as handle:
            raw = handle.read()
        payload = json.loads(raw)
        return list(payload.get("results", [])), sha256_bytes(raw), True
    path = f"/v2/aggs/ticker/{symbol}/range/1/minute/{start}/{end}"
    payload = client.get_json(path, params={"adjusted": "false", "sort": "asc", "limit": 50000})
    combined_rows = payload.get("results", [])
    if not isinstance(combined_rows, list):
        raise MassiveRequestError(f"Massive returned invalid results for {symbol}")
    page_count = 1
    next_url = payload.get("next_url")
    while next_url:
        parsed = urlsplit(str(next_url))
        safe_query = urlencode(
            [(key, value) for key, value in parse_qsl(parsed.query) if key.lower() != "apikey"]
        )
        next_path = parsed.path + (f"?{safe_query}" if safe_query else "")
        next_payload = client.get_json(next_path)
        page_rows = next_payload.get("results", [])
        if not isinstance(page_rows, list):
            raise MassiveRequestError(f"Massive returned invalid paginated results for {symbol}")
        combined_rows.extend(page_rows)
        next_url = next_payload.get("next_url")
        page_count += 1
    persisted = {"status": payload.get("status", "OK"), "results": combined_rows, "page_count": page_count}
    raw = stable_json_bytes(persisted)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw_path, "wb") as handle:
        handle.write(raw)
    return combined_rows, sha256_bytes(raw), False


def _load_or_fetch_splits(
    client: MassiveClient,
    *,
    symbol: str,
    start: str,
    end: str,
    raw_path: Path,
) -> tuple[list[dict[str, Any]], str, bool]:
    if raw_path.exists():
        with gzip.open(raw_path, "rb") as handle:
            raw = handle.read()
        return list(json.loads(raw).get("results", [])), sha256_bytes(raw), True
    payload = client.get_json(
        "/v3/reference/splits",
        params={"ticker": symbol, "execution_date.gte": start, "execution_date.lte": end,
                "sort": "execution_date", "order": "asc", "limit": 1000},
    )
    rows = payload.get("results", [])
    if not isinstance(rows, list):
        raise MassiveRequestError(f"Massive returned invalid split results for {symbol}")
    persisted = {"status": payload.get("status", "OK"), "results": rows}
    raw = stable_json_bytes(persisted)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw_path, "wb") as handle:
        handle.write(raw)
    return rows, sha256_bytes(raw), False


def _window(event: dict[str, Any]) -> tuple[str, str]:
    session = pd.Timestamp(event["decision_session"])
    return session_offset(session, -25).date().isoformat(), session_offset(session, 5).date().isoformat()


def _control_support_windows(event: dict[str, Any]) -> tuple[tuple[str, str], tuple[str, str]]:
    """Supplement the frozen 25/5 event window for ±20-session placebos."""

    session = pd.Timestamp(event["decision_session"])
    return (
        (session_offset(session, -41).date().isoformat(), session_offset(session, -26).date().isoformat()),
        (session_offset(session, 6).date().isoformat(), session_offset(session, 25).date().isoformat()),
    )


def _session_counts(minutes: pd.DataFrame) -> dict[tuple[str, str], int]:
    regular = minutes.loc[minutes["session"] == "regular"].copy()
    if regular.empty:
        return {}
    regular["session_date"] = regular["timestamp_utc"].dt.tz_convert("America/New_York").dt.date.astype(str)
    return {
        (str(symbol), str(day)): int(count)
        for (symbol, day), count in regular.groupby(["symbol_as_of_bar", "session_date"]).size().items()
    }


def audit_derived_15m(bars: pd.DataFrame) -> dict[str, Any]:
    if bars.empty:
        return {"status": "FAIL", "rows": 0, "anchor_violations": 0, "bar_count_violations": []}
    work = bars.copy()
    work["session_date"] = work["timestamp_utc"].dt.tz_convert("America/New_York").dt.date.astype(str)
    anchor_violations = 0
    for row in work[["timestamp_utc", "session_date"]].to_dict("records"):
        opening = pd.Timestamp(row["session_date"] + " 09:30", tz="America/New_York").tz_convert("UTC")
        if int((pd.Timestamp(row["timestamp_utc"]) - opening).total_seconds()) % 900 != 0:
            anchor_violations += 1
    bar_count_violations: list[dict[str, Any]] = []
    for (security_id, day), count in work.groupby(["security_id", "session_date"]).size().items():
        expected = expected_regular_minutes(day) // 15
        if int(count) != expected:
            bar_count_violations.append(
                {"security_id": str(security_id), "session_date": str(day), "actual": int(count), "expected": expected}
            )
    passed = anchor_violations == 0 and not bar_count_violations
    return {
        "status": "PASS" if passed else "FAIL", "rows": len(work),
        "anchor_violations": anchor_violations, "bar_count_violations": bar_count_violations,
    }


def backfill_event_windows(
    client: MassiveClient,
    *,
    canonical_events_path: Path,
    output_root: Path,
    history_start: date,
    history_end: date,
    symbols: set[str] | None = None,
    include_context: bool = True,
    sector_etf_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    events = pd.read_parquet(canonical_events_path)
    events = events.loc[events["eligibility_status"] == "ELIGIBLE"].copy()
    if symbols:
        events = events.loc[events["symbol_as_of_event"].str.upper().isin(symbols)]
    events = events.sort_values(["decision_session", "accession_number"], kind="stable")
    sector_map = sector_etf_map or SECTOR_ETF

    coverage_seed: dict[str, dict[str, Any]] = {}
    requests: dict[tuple[str, str, str], dict[str, Any]] = {}
    request_events: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for event in events.to_dict("records"):
        event_id = str(event["event_id"])
        start, end = _window(event)
        base = {
            "event_id": event_id,
            "accession_number": str(event["accession_number"]),
            "symbol": str(event["symbol_as_of_event"]).upper(),
            "decision_session": str(event["decision_session"]),
            "window_start": start,
            "window_end": end,
            "status": "PENDING",
            "missing_data_reason": None,
        }
        if start < history_start.isoformat():
            base.update(status="EXCLUDED", missing_data_reason="LEFT_CENSORED_FREE_WINDOW")
            coverage_seed[event_id] = base
            continue
        if end > history_end.isoformat():
            base.update(status="EXCLUDED", missing_data_reason="RIGHT_CENSORED_FREE_WINDOW")
            coverage_seed[event_id] = base
            continue
        coverage_seed[event_id] = base
        assets = [(base["symbol"], str(event["security_id"]), "subject")]
        if include_context:
            assets.append(("SPY", "ETF_SPY", "market_context"))
            sector = sector_map.get(base["symbol"])
            if sector:
                assets.append((sector, f"ETF_{sector}", "sector_context"))
        for asset, security_id, role in assets:
            key = (asset, start, end)
            requests[key] = {"symbol": asset, "security_id": security_id, "role": role}
            request_events[key].add(event_id)
            for support_start, support_end in _control_support_windows(event):
                if support_start < history_start.isoformat() or support_end > history_end.isoformat():
                    base["control_support_status"] = "CENSORED_FREE_WINDOW"
                    continue
                support_key = (asset, support_start, support_end)
                requests[support_key] = {
                    "symbol": asset, "security_id": security_id, "role": "control_support"
                }
                request_events[support_key].add(event_id)
        base.setdefault("control_support_status", "REQUESTED")

    requests, request_events = merge_overlapping_requests(requests, request_events)

    minute_frames: list[pd.DataFrame] = []
    sources: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    checkpoint_path = output_root / "checkpoint.json"
    checkpoint_metadata = artifact_metadata(
        schema_version=SCHEMA_VERSION,
        parameters={"canonical_events": str(canonical_events_path), "history_start": history_start.isoformat(),
                    "history_end": history_end.isoformat(), "lookback_sessions": 25,
                    "forward_sessions": 5, "control_support_lookback_sessions": 41,
                    "control_support_forward_sessions": 25, "include_context": include_context},
        source_paths=[canonical_events_path],
    )
    for (asset, start, end), request in sorted(requests.items(), key=lambda item: (item[0][1], item[0][0])):
        raw_path = output_root / "raw" / asset / f"{start}_{end}.json.gz"
        try:
            rows, digest, cache_hit = _load_or_fetch(
                client, symbol=asset, start=start, end=end, raw_path=raw_path
            )
            canonical = canonicalize_massive_window(
                asset, rows, security_id=str(request["security_id"])
            )
            minute_frames.append(canonical)
            sources.append(
                {
                    "symbol": asset, "window_start": start, "window_end": end,
                    "role": request["role"], "raw_path": str(raw_path), "raw_sha256": digest,
                    "raw_rows": len(rows), "cache_hit": cache_hit,
                }
            )
        except (MassiveRequestError, ValueError, OSError) as exc:
            failure = {"symbol": asset, "window_start": start, "window_end": end, "reason": type(exc).__name__}
            failures.append(failure)
            for event_id in request_events[(asset, start, end)]:
                if request["role"] == "control_support":
                    coverage_seed[event_id]["control_support_status"] = "INCOMPLETE"
                else:
                    coverage_seed[event_id].update(status="INCOMPLETE", missing_data_reason="MARKET_DOWNLOAD_FAILED")
        write_json(
            checkpoint_path,
            {**checkpoint_metadata, "completed_sources": sources, "failures": failures,
             "missing_data_reasons": failures, "planned_price_sources": len(requests)},
        )

    split_rows: list[dict[str, Any]] = []
    split_sources: list[dict[str, Any]] = []
    security_by_symbol = {str(metadata["symbol"]): str(metadata["security_id"]) for metadata in requests.values()}
    events_by_asset: dict[str, set[str]] = defaultdict(set)
    for (asset, _start, _end), event_ids in request_events.items():
        events_by_asset[asset].update(event_ids)
    for asset in sorted(security_by_symbol):
        raw_path = output_root / "raw" / "corporate_actions" / "splits" / f"{asset}.json.gz"
        try:
            provider_rows, digest, cache_hit = _load_or_fetch_splits(
                client, symbol=asset, start=history_start.isoformat(), end=history_end.isoformat(), raw_path=raw_path
            )
            for row in provider_rows:
                split_rows.append(
                    {"schema_version": "equity_split_v1", "security_id": security_by_symbol[asset],
                     "symbol_as_of_action": asset, "execution_date": row.get("execution_date"),
                     "split_from": row.get("split_from"), "split_to": row.get("split_to"),
                     "provider_action_id": row.get("id"), "source_sha256": digest,
                     "promotion_allowed": False}
                )
            split_sources.append(
                {"symbol": asset, "raw_path": str(raw_path), "raw_sha256": digest,
                 "rows": len(provider_rows), "cache_hit": cache_hit}
            )
        except (MassiveRequestError, ValueError, OSError) as exc:
            failures.append(
                {"symbol": asset, "window_start": history_start.isoformat(), "window_end": history_end.isoformat(),
                 "reason": "CORPORATE_ACTION_DOWNLOAD_FAILED", "error_type": type(exc).__name__}
            )
            for event_id in events_by_asset[asset]:
                coverage_seed[event_id].update(
                    status="INCOMPLETE", missing_data_reason="CORPORATE_ACTION_UNRESOLVED"
                )
        write_json(
            checkpoint_path,
            {**checkpoint_metadata, "completed_sources": sources,
             "completed_corporate_action_sources": split_sources,
             "failures": failures, "missing_data_reasons": failures,
             "planned_price_sources": len(requests),
             "planned_corporate_action_sources": len(security_by_symbol)},
        )

    if minute_frames:
        minutes = pd.concat(minute_frames, ignore_index=True)
        minutes = minutes.drop_duplicates(["security_id", "timestamp_utc"], keep="first")
        minutes = minutes.sort_values(["security_id", "timestamp_utc"], kind="stable").reset_index(drop=True)
    else:
        minutes = pd.DataFrame()
    splits = pd.DataFrame(
        split_rows,
        columns=["schema_version", "security_id", "symbol_as_of_action", "execution_date",
                 "split_from", "split_to", "provider_action_id", "source_sha256", "promotion_allowed"],
    )
    study_minutes = apply_split_adjustments(minutes, splits) if not minutes.empty else pd.DataFrame()
    bars_15m = aggregate_regular_15m(study_minutes) if not study_minutes.empty else pd.DataFrame()
    bars_1d = aggregate_regular_1d(study_minutes) if not study_minutes.empty else pd.DataFrame()
    for frame, version in (
        (minutes, "equity_market_1m_v1"),
        (study_minutes, "equity_market_1m_split_adjusted_v1"),
        (bars_15m, "equity_market_15m_v1"),
        (bars_1d, "equity_market_1d_v1"),
    ):
        if not frame.empty:
            frame["schema_version"] = version
            frame["promotion_allowed"] = False
    counts = _session_counts(minutes) if not minutes.empty else {}

    coverage_rows: list[dict[str, Any]] = []
    for event in events.to_dict("records"):
        event_id = str(event["event_id"])
        result = coverage_seed[event_id]
        if result["status"] in {"EXCLUDED", "INCOMPLETE"}:
            coverage_rows.append(result)
            continue
        symbol = result["symbol"]
        decision = pd.Timestamp(result["decision_session"])
        horizon_days = [session_offset(decision, offset).date().isoformat() for offset in range(0, 6)]
        required_days = [session_offset(decision, offset).date().isoformat() for offset in range(-25, 6)]
        ratios = []
        for day in horizon_days:
            actual = counts.get((symbol, day), 0)
            expected = expected_regular_minutes(day)
            ratios.append(actual / expected if expected else 0.0)
        complete_path = all(ratio >= 0.98 for ratio in ratios)
        full_window_exact = all(
            counts.get((symbol, required_day), 0) == expected_regular_minutes(required_day)
            for required_day in required_days
        )
        complete = complete_path and full_window_exact
        result.update(
            status="COMPLETE" if complete else "INCOMPLETE",
            missing_data_reason=None if complete else (
                "INCOMPLETE_D0_D5_PATH" if not complete_path else "INCOMPLETE_REQUIRED_25_5_WINDOW"
            ),
            d0_d5_session_coverage=ratios,
            minimum_d0_d5_session_coverage=min(ratios) if ratios else 0.0,
            full_required_window_exact=full_window_exact,
            control_support_status=(
                "COMPLETE" if result.get("control_support_status") == "REQUESTED"
                else result.get("control_support_status")
            ),
        )
        coverage_rows.append(result)

    canonical_root = output_root / "canonical"
    canonical_root.mkdir(parents=True, exist_ok=True)
    minute_path = canonical_root / "event_windows_1m.parquet"
    adjusted_minute_path = canonical_root / "event_windows_1m_split_adjusted.parquet"
    bars_15m_path = canonical_root / "event_windows_15m.parquet"
    bars_1d_path = canonical_root / "event_windows_1d.parquet"
    coverage_path = output_root / "event_window_coverage.parquet"
    splits_path = canonical_root / "corporate_actions_splits.parquet"
    minutes.to_parquet(minute_path, index=False)
    study_minutes.to_parquet(adjusted_minute_path, index=False)
    bars_15m.to_parquet(bars_15m_path, index=False)
    bars_1d.to_parquet(bars_1d_path, index=False)
    coverage_frame = pd.DataFrame(coverage_rows)
    if not coverage_frame.empty:
        coverage_frame["schema_version"] = "equity_event_window_coverage_v1"
        coverage_frame["promotion_allowed"] = False
    coverage_frame.to_parquet(coverage_path, index=False)
    splits.to_parquet(splits_path, index=False)

    audit = audit_canonical_minutes(minutes, strict_session_minutes=True) if not minutes.empty else {"status": "FAIL", "rows": 0}
    derived_15m_audit = audit_derived_15m(bars_15m)
    eligible_coverage = [row for row in coverage_rows if row["status"] != "EXCLUDED"]
    full = [row for row in eligible_coverage if row["status"] == "COMPLETE"]
    d0_d5_full = [
        row for row in eligible_coverage
        if float(row.get("minimum_d0_d5_session_coverage", 0.0)) >= 0.98
    ]
    full_rate = len(full) / len(eligible_coverage) if eligible_coverage else 0.0
    d0_d5_rate = len(d0_d5_full) / len(eligible_coverage) if eligible_coverage else 0.0
    parameters = {
        "history_start": history_start.isoformat(), "history_end": history_end.isoformat(),
        "lookback_sessions": 25, "forward_sessions": 5, "include_context": include_context,
        "control_support_lookback_sessions": 41, "control_support_forward_sessions": 25,
        "massive_calls_per_minute_max": 5,
    }
    report = {
        **artifact_metadata(schema_version=SCHEMA_VERSION, parameters=parameters, source_paths=[canonical_events_path]),
        "input_eligible_events": int(len(events)),
        "requests": len(requests),
        "sources": sources,
        "corporate_action_sources": split_sources,
        "failures": failures,
        "missing_data_reasons": [row for row in coverage_rows if row.get("missing_data_reason")],
        "left_censored_events": sum(row.get("missing_data_reason") == "LEFT_CENSORED_FREE_WINDOW" for row in coverage_rows),
        "d0_d5_complete_events": len(d0_d5_full),
        "d0_d5_complete_rate": d0_d5_rate,
        "full_25_5_window_events": len(full),
        "full_25_5_window_rate": full_rate,
        "market_window_acceptance_pass": d0_d5_rate >= 0.98,
        "audit": {"minutes_1m": audit, "derived_15m": derived_15m_audit},
        "outputs": {
            "minutes_1m": str(minute_path), "regular_15m": str(bars_15m_path),
            "minutes_1m_split_adjusted": str(adjusted_minute_path),
            "regular_1d": str(bars_1d_path), "coverage": str(coverage_path), "checkpoint": str(checkpoint_path),
            "corporate_actions_splits": str(splits_path),
        },
        "overall_status": "PASS" if not failures and audit.get("status") == "PASS" and derived_15m_audit.get("status") == "PASS" and full_rate >= 0.98 else "FAIL",
    }
    report_path = output_root / "event_window_backfill_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-events", type=Path, required=True)
    parser.add_argument("--symbols", nargs="*")
    parser.add_argument("--history-start", type=date.fromisoformat, required=True)
    parser.add_argument("--history-end", type=date.fromisoformat, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data/equity_research/event_windows"))
    parser.add_argument("--min-interval-seconds", type=float, default=12.1)
    parser.add_argument("--no-context", action="store_true")
    parser.add_argument("--sector-map", type=Path, help="Optional JSON symbol-to-sector-ETF mapping")
    args = parser.parse_args()
    load_dotenv()
    api_key = os.getenv("MASSIVE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("MASSIVE_API_KEY is missing from the environment or .env")
    sector_map = None
    if args.sector_map:
        loaded = json.loads(args.sector_map.read_text(encoding="utf-8"))
        sector_map = loaded.get("symbols", loaded) if isinstance(loaded, dict) else None
    report = backfill_event_windows(
        MassiveClient(api_key, min_interval_seconds=args.min_interval_seconds),
        canonical_events_path=args.canonical_events,
        output_root=args.output_root,
        history_start=args.history_start,
        history_end=args.history_end,
        symbols={str(item).upper() for item in args.symbols} if args.symbols else None,
        include_context=not args.no_context,
        sector_etf_map=sector_map,
    )
    print(json.dumps({"status": report["overall_status"], "outputs": report["outputs"], "report": report["report_path"]}, indent=2))
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
