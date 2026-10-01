"""Build a resumable liquid $5-$50 common-stock candidate snapshot.

This is a candidate-discovery artifact, not a final point-in-time event
universe. It applies the locked price and trailing 20-session liquidity rules.
The 60-session listing-history rule is deliberately deferred until event-level
history is available and is exposed as a pending status in every output row.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

import pandas as pd
from dotenv import load_dotenv

from analysis.equity_research.adapters.massive_client import MassiveClient
from analysis.equity_research.evidence import artifact_metadata, sha256_file, stable_json_bytes, write_json
from analysis.equity_research.xnys import session_offset, sessions_in_range


SCHEMA_VERSION = "equity_catalyst_candidate_universe_v1"
DEFAULT_OUTPUT_ROOT = Path("data/equity_research/catalyst_universe")
COMMON_STOCK_TYPE = "CS"
ALLOWED_EXCHANGES = {"XNYS", "XNAS", "XASE"}


def trailing_sessions(as_of_session: date | str, count: int = 20) -> list[str]:
    """Return `count` completed XNYS session labels ending at as_of_session."""

    if count < 1:
        raise ValueError("session count must be positive")
    end = pd.Timestamp(as_of_session).normalize()
    start = session_offset(end, -(count - 1))
    return [stamp.date().isoformat() for stamp in sessions_in_range(start, end)]


def _read_gzip_json(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rb") as handle:
        payload = json.loads(handle.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"cached Massive payload must be an object: {path}")
    return payload


def _write_gzip_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            zipped.write(stable_json_bytes(payload))


def _load_or_fetch(path: Path, fetch: Callable[[], dict[str, Any]]) -> tuple[dict[str, Any], bool]:
    if path.exists():
        return _read_gzip_json(path), True
    payload = fetch()
    _write_gzip_json(path, payload)
    return payload, False


def _next_request(next_url: str) -> tuple[str, dict[str, Any]]:
    parsed = urlsplit(next_url)
    if parsed.netloc and parsed.netloc.lower() != "api.massive.com":
        raise ValueError("Massive pagination attempted to leave api.massive.com")
    params: dict[str, Any] = {}
    for key, values in parse_qs(parsed.query).items():
        params[key] = values[-1] if len(values) == 1 else values
    return parsed.path, params


def download_reference_common_stocks(
    client: MassiveClient,
    *,
    as_of_session: str,
    raw_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    raw_paths: list[Path] = []
    cache_hits = 0
    path = "/v3/reference/tickers"
    params: dict[str, Any] = {
        "market": "stocks",
        "type": COMMON_STOCK_TYPE,
        "active": "true",
        "date": as_of_session,
        "limit": 1000,
        "sort": "ticker",
        "order": "asc",
    }
    page = 1
    while True:
        raw_path = raw_root / "reference" / as_of_session / f"page_{page:03d}.json.gz"
        payload, hit = _load_or_fetch(
            raw_path, lambda p=path, q=params: client.get_json(p, params=q)
        )
        raw_paths.append(raw_path)
        cache_hits += int(hit)
        results = payload.get("results", [])
        if not isinstance(results, list):
            raise ValueError(f"Massive reference page {page} has non-list results")
        rows.extend(row for row in results if isinstance(row, dict))
        next_url = payload.get("next_url")
        if not next_url:
            break
        path, params = _next_request(str(next_url))
        page += 1
    frame = pd.DataFrame(rows)
    if frame.empty or "ticker" not in frame:
        raise ValueError("Massive returned no reference common stocks")
    frame = frame.sort_values("ticker").drop_duplicates("ticker", keep="last").reset_index(drop=True)
    return frame, {
        "pages": page,
        "rows": len(frame),
        "cache_hits": cache_hits,
        "raw_paths": raw_paths,
    }


def download_grouped_daily(
    client: MassiveClient,
    *,
    session_dates: list[str],
    raw_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frames: list[pd.DataFrame] = []
    raw_paths: list[Path] = []
    cache_hits = 0
    row_counts: dict[str, int] = {}
    for session_date in session_dates:
        raw_path = raw_root / "grouped_daily" / f"{session_date}.json.gz"
        endpoint = f"/v2/aggs/grouped/locale/us/market/stocks/{session_date}"
        payload, hit = _load_or_fetch(
            raw_path, lambda p=endpoint: client.get_json(p, params={"adjusted": "false"})
        )
        raw_paths.append(raw_path)
        cache_hits += int(hit)
        results = payload.get("results", [])
        rows = [row for row in results if isinstance(row, dict)] if isinstance(results, list) else []
        row_counts[session_date] = len(rows)
        if not rows:
            continue
        frame = pd.DataFrame(rows).rename(
            columns={
                "T": "ticker", "o": "open", "h": "high", "l": "low", "c": "close",
                "v": "volume", "vw": "vwap", "n": "transactions", "t": "timestamp_ms",
            }
        )
        frame["session_date"] = session_date
        frames.append(frame)
    if not frames:
        raise ValueError("Massive returned no grouped daily rows")
    daily = pd.concat(frames, ignore_index=True)
    required = {"ticker", "close", "volume", "session_date"}
    missing = required.difference(daily.columns)
    if missing:
        raise ValueError(f"grouped daily data missing columns: {sorted(missing)}")
    return daily, {
        "sessions_requested": len(session_dates),
        "sessions_with_rows": sum(count > 0 for count in row_counts.values()),
        "cache_hits": cache_hits,
        "rows_by_session": row_counts,
        "raw_paths": raw_paths,
    }


def build_candidate_universe(
    reference: pd.DataFrame,
    daily: pd.DataFrame,
    *,
    as_of_session: str,
    lookback_sessions: int = 20,
    minimum_price: float = 5.0,
    maximum_price: float = 50.0,
    minimum_median_dollar_volume: float = 20_000_000.0,
) -> pd.DataFrame:
    """Apply only observable candidate rules; never infer 60-session history."""

    work = daily.copy()
    work["ticker"] = work["ticker"].astype(str)
    work["session_date"] = pd.to_datetime(work["session_date"]).dt.date.astype(str)
    work["close"] = pd.to_numeric(work["close"], errors="coerce")
    work["volume"] = pd.to_numeric(work["volume"], errors="coerce")
    work["dollar_volume"] = work["close"] * work["volume"]
    stats = work.groupby("ticker", as_index=False).agg(
        observed_sessions=("session_date", "nunique"),
        median_dollar_volume_20d=("dollar_volume", "median"),
    )
    prices = work.loc[work["session_date"] == as_of_session, ["ticker", "close"]].rename(
        columns={"close": "prior_close"}
    )
    prices = prices.sort_values("ticker").drop_duplicates("ticker", keep="last")

    instruments = reference.copy()
    instruments["ticker"] = instruments["ticker"].astype(str)
    instruments["type"] = instruments.get("type", "").astype(str).str.upper()
    instruments["primary_exchange"] = instruments.get("primary_exchange", "").astype(str).str.upper()
    instruments = instruments.loc[
        instruments["type"].eq(COMMON_STOCK_TYPE)
        & instruments["primary_exchange"].isin(ALLOWED_EXCHANGES)
    ]
    candidates = instruments.merge(stats, on="ticker", how="inner").merge(prices, on="ticker", how="inner")
    candidates = candidates.loc[
        candidates["observed_sessions"].eq(lookback_sessions)
        & candidates["prior_close"].between(minimum_price, maximum_price, inclusive="both")
        & candidates["median_dollar_volume_20d"].ge(minimum_median_dollar_volume)
    ].copy()
    candidates = candidates.sort_values(
        ["median_dollar_volume_20d", "ticker"], ascending=[False, True]
    ).reset_index(drop=True)
    candidates.insert(0, "as_of_session", as_of_session)
    candidates.insert(1, "liquidity_rank", range(1, len(candidates) + 1))
    candidates["listing_history_status"] = "PENDING_EVENT_LEVEL_60_SESSION_CHECK"
    candidates["eligible_for_event_study"] = False
    candidates["schema_version"] = SCHEMA_VERSION
    candidates["promotion_allowed"] = False
    return candidates


def run_snapshot(
    client: MassiveClient,
    *,
    as_of_session: date | str,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> dict[str, Any]:
    session = pd.Timestamp(as_of_session).date().isoformat()
    dates = trailing_sessions(session, 20)
    raw_root = output_root / "raw"
    reference, reference_meta = download_reference_common_stocks(
        client, as_of_session=session, raw_root=raw_root
    )
    daily, daily_meta = download_grouped_daily(client, session_dates=dates, raw_root=raw_root)
    universe = build_candidate_universe(reference, daily, as_of_session=session)

    canonical_root = output_root / "canonical"
    canonical_root.mkdir(parents=True, exist_ok=True)
    output_path = canonical_root / f"candidate_universe_{session}.parquet"
    universe.to_parquet(output_path, index=False)
    source_paths = [*reference_meta.pop("raw_paths"), *daily_meta.pop("raw_paths")]
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={
                "as_of_session": session,
                "lookback_sessions": 20,
                "minimum_price": 5.0,
                "maximum_price": 50.0,
                "minimum_median_dollar_volume": 20_000_000.0,
                "minimum_listing_sessions": 60,
                "listing_rule_applied": False,
            },
            source_paths=source_paths,
        ),
        "status": "CANDIDATE_SNAPSHOT_READY",
        "candidate_rows": len(universe),
        "reference": reference_meta,
        "grouped_daily": daily_meta,
        "pending_checks": ["EVENT_LEVEL_60_SESSION_LISTING_HISTORY"],
        "interpretation": "Candidate discovery only; rows are not yet eligible events or executable trades.",
        "outputs": {"candidate_universe": str(output_path)},
        "output_sha256": sha256_file(output_path),
        "promotion_allowed": False,
    }
    report_path = output_root / f"candidate_universe_{session}_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of-session", type=date.fromisoformat, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--min-interval-seconds", type=float, default=12.1)
    args = parser.parse_args()
    load_dotenv()
    api_key = os.getenv("MASSIVE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("MASSIVE_API_KEY is missing from the environment or .env")
    client = MassiveClient(api_key, min_interval_seconds=args.min_interval_seconds)
    report = run_snapshot(client, as_of_session=args.as_of_session, output_root=args.output_root)
    print(json.dumps({
        "status": report["status"],
        "candidate_rows": report["candidate_rows"],
        "output": report["outputs"]["candidate_universe"],
        "report": report["report_path"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
