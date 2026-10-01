"""Build a small SEC 8-K Item 2.02 metadata index for the pilot symbols."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from analysis.equity_research.adapters.sec_client import SecClient
from analysis.equity_research.massive_fixture_builder import DEFAULT_SYMBOLS


SCHEMA_VERSION = "sec_8k_item_202_fixture_v1"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
DEFAULT_LINEAGE_PATH = Path("analysis/equity_research/identity_lineage.json")


def _stable_json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _write_raw(path: Path, payload: dict[str, Any]) -> str:
    raw = _stable_json_bytes(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as handle:
        handle.write(raw)
    return hashlib.sha256(raw).hexdigest()


def ticker_cik_map(payload: dict[str, Any]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for row in payload.values():
        if not isinstance(row, dict):
            continue
        ticker = str(row.get("ticker", "")).upper().strip()
        cik = row.get("cik_str")
        if ticker and isinstance(cik, int):
            mapping[ticker] = cik
    return mapping


def load_identity_lineage(path: Path = DEFAULT_LINEAGE_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    lineages = payload.get("lineages", {}) if isinstance(payload, dict) else {}
    return {
        str(symbol).upper(): row
        for symbol, row in lineages.items()
        if isinstance(row, dict)
    }


def extract_item_202_events(
    symbol: str,
    cik: int,
    submissions: dict[str, Any],
    *,
    start_date: date,
    security_id: str | None = None,
) -> list[dict[str, Any]]:
    recent = submissions.get("filings", {}).get("recent", {})
    if not isinstance(recent, dict):
        return []
    fields = (
        "accessionNumber",
        "filingDate",
        "reportDate",
        "acceptanceDateTime",
        "form",
        "items",
        "primaryDocument",
        "primaryDocDescription",
    )
    lengths = [len(recent.get(field, [])) for field in fields if isinstance(recent.get(field), list)]
    if not lengths:
        return []
    count = min(lengths)
    events: list[dict[str, Any]] = []
    for index in range(count):
        row = {field: recent.get(field, [None] * count)[index] for field in fields}
        if row["form"] != "8-K" or "2.02" not in str(row["items"] or ""):
            continue
        try:
            filed = date.fromisoformat(str(row["filingDate"]))
        except ValueError:
            continue
        if filed < start_date:
            continue
        accession = str(row["accessionNumber"])
        accession_compact = accession.replace("-", "")
        primary_document = str(row["primaryDocument"])
        document_url = (
            f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession_compact}/{primary_document}"
        )
        accepted = pd.to_datetime(row["acceptanceDateTime"], utc=True, errors="coerce")
        events.append(
            {
                "event_index_id": f"SEC_{accession}",
                "security_id": security_id or f"SEC_CIK_{cik:010d}",
                "symbol_as_of_event": symbol,
                "cik": cik,
                "event_type": "sec_8k",
                "filing_item": "2.02",
                "accession_number": accession,
                "filing_date": filed.isoformat(),
                "report_date": row["reportDate"],
                "accepted_at_utc": accepted.isoformat() if not pd.isna(accepted) else None,
                "primary_document": primary_document,
                "primary_document_description": row["primaryDocDescription"],
                "document_url": document_url,
                "content_sha256": None,
                "canonical_event_ready": False,
            }
        )
    return events


def build_sec_fixture(
    client: SecClient,
    *,
    symbols: tuple[str, ...],
    start_date: date,
    output_root: Path,
    identity_lineage: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ticker_payload = client.get_json(TICKER_MAP_URL)
    raw_root = output_root / "raw"
    ticker_hash = _write_raw(raw_root / "company_tickers.json.gz", ticker_payload)
    cik_by_ticker = ticker_cik_map(ticker_payload)
    lineage = identity_lineage if identity_lineage is not None else load_identity_lineage()
    missing_symbols = [symbol for symbol in symbols if symbol not in cik_by_ticker]
    events: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    per_symbol: dict[str, int] = {}
    for symbol in symbols:
        if symbol not in cik_by_ticker:
            per_symbol[symbol] = 0
            continue
        current_cik = cik_by_ticker[symbol]
        lineage_row = lineage.get(symbol, {})
        lineage_ciks = [
            int(row["cik"])
            for row in lineage_row.get("sec_ciks", [])
            if isinstance(row, dict) and isinstance(row.get("cik"), int)
        ]
        ciks = tuple(dict.fromkeys([*lineage_ciks, current_cik]))
        stable_security_id = str(
            lineage_row.get("stable_security_id") or f"SEC_CIK_{current_cik:010d}"
        )
        symbol_events: list[dict[str, Any]] = []
        for cik in ciks:
            url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
            submissions = client.get_json(url)
            raw_path = raw_root / f"CIK{cik:010d}.json.gz"
            digest = _write_raw(raw_path, submissions)
            cik_events = extract_item_202_events(
                symbol,
                cik,
                submissions,
                start_date=start_date,
                security_id=stable_security_id,
            )
            symbol_events.extend(cik_events)
            sources.append(
                {
                    "symbol": symbol,
                    "cik": cik,
                    "current_ticker_map_cik": cik == current_cik,
                    "identity_lineage_applied": symbol in lineage,
                    "raw_path": str(raw_path),
                    "raw_sha256": digest,
                    "item_202_events": len(cik_events),
                }
            )
        deduplicated = {
            str(event["accession_number"]): event for event in symbol_events
        }
        events.extend(deduplicated.values())
        per_symbol[symbol] = len(deduplicated)

    events_frame = pd.DataFrame(events)
    canonical_root = output_root / "canonical"
    canonical_root.mkdir(parents=True, exist_ok=True)
    events_path = canonical_root / "sec_8k_item_202_event_index.parquet"
    if events_frame.empty:
        pd.DataFrame(
            columns=[
                "event_index_id",
                "security_id",
                "symbol_as_of_event",
                "cik",
                "event_type",
                "filing_item",
                "accession_number",
                "filing_date",
                "accepted_at_utc",
                "document_url",
                "content_sha256",
                "canonical_event_ready",
            ]
        ).to_parquet(events_path, index=False)
    else:
        events_frame.sort_values(["accepted_at_utc", "symbol_as_of_event"]).to_parquet(
            events_path, index=False
        )

    accepted_values = [event["accepted_at_utc"] for event in events if event["accepted_at_utc"]]
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "start_date": start_date.isoformat(),
        "symbols": list(symbols),
        "missing_symbols": missing_symbols,
        "ticker_map_raw_path": str(raw_root / "company_tickers.json.gz"),
        "ticker_map_sha256": ticker_hash,
        "sources": sources,
        "event_rows": len(events),
        "per_symbol": per_symbol,
        "identity_lineage_path": str(DEFAULT_LINEAGE_PATH),
        "identity_lineages_applied": sorted(symbol for symbol in symbols if symbol in lineage),
        "earliest_accepted_at_utc": min(accepted_values) if accepted_values else None,
        "latest_accepted_at_utc": max(accepted_values) if accepted_values else None,
        "event_index_path": str(events_path),
        "documents_downloaded": 0,
        "canonical_events_ready": 0,
        "note": "Metadata index only; primary documents require a later hashed download step.",
        "overall_status": "PASS"
        if not missing_symbols and bool(events) and all(per_symbol.get(symbol, 0) > 0 for symbol in symbols)
        else "FAIL",
        "promotion_allowed": False,
    }
    report_path = output_root / "sec_8k_item_202_fixture_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument(
        "--start-date",
        type=date.fromisoformat,
        default=datetime.now(timezone.utc).date() - timedelta(days=730),
    )
    parser.add_argument("--output-root", type=Path, default=Path("data/equity_research/fixtures/sec"))
    args = parser.parse_args()
    load_dotenv()
    user_agent = os.getenv("SEC_USER_AGENT", "").strip()
    if not user_agent:
        raise SystemExit("SEC_USER_AGENT is missing from the environment or .env")
    symbols = tuple(dict.fromkeys(str(symbol).upper() for symbol in args.symbols))
    client = SecClient(user_agent)
    report = build_sec_fixture(
        client,
        symbols=symbols,
        start_date=args.start_date,
        output_root=args.output_root,
    )
    print(
        json.dumps(
            {
                "overall_status": report["overall_status"],
                "symbols": len(report["symbols"]),
                "event_rows": report["event_rows"],
                "missing_symbols": report["missing_symbols"],
                "event_index": report["event_index_path"],
                "report": report["report_path"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
