"""Build a historical SEC catalyst-candidate index without survivorship claims.

Quarterly SEC master indexes provide the filing population. Massive active and
delisted common-stock reference rows are used only for provisional CIK-to-
security mapping. Acceptance times, 8-K item numbers, event-date price/liquidity
and 60-session listing history remain explicit pending enrichments.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
from datetime import date
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from dotenv import load_dotenv

from analysis.equity_research.adapters.massive_client import MassiveClient
from analysis.equity_research.adapters.sec_client import SecClient
from analysis.equity_research.catalyst_universe import (
    _load_or_fetch,
    _next_request,
    _read_gzip_json,
)
from analysis.equity_research.evidence import artifact_metadata, sha256_file, write_json


SCHEMA_VERSION = "sec_catalyst_candidate_index_v1"
SEC_MASTER_BASE = "https://www.sec.gov/Archives/edgar/full-index"
ALLOWED_FORMS = {
    "8-K",
    "8-K/A",
    "S-3",
    "S-3/A",
    "S-3ASR",
    "S-3ASR/A",
    "424B5",
}
ALLOWED_EXCHANGES = {"XNYS", "XNAS", "XASE"}


def quarter_keys(start: date, end: date) -> list[tuple[int, int]]:
    if end < start:
        raise ValueError("end date must be on or after start date")
    output: list[tuple[int, int]] = []
    for year in range(start.year, end.year + 1):
        first = 1 if year > start.year else (start.month - 1) // 3 + 1
        last = 4 if year < end.year else (end.month - 1) // 3 + 1
        output.extend((year, quarter) for quarter in range(first, last + 1))
    return output


def parse_master_index(payload: bytes, *, source_url: str) -> pd.DataFrame:
    """Parse SEC's pipe-delimited quarterly master.idx format."""

    text = payload.decode("latin-1", errors="replace")
    rows: list[dict[str, Any]] = []
    in_body = False
    for line in text.splitlines():
        if not in_body:
            if line.startswith("-") and len(line) >= 10:
                in_body = True
            continue
        parts = line.split("|", 4)
        if len(parts) != 5:
            continue
        cik_text, company_name, form, filing_date, filename = (part.strip() for part in parts)
        if form.upper() not in ALLOWED_FORMS:
            continue
        try:
            cik = int(cik_text)
            filed = date.fromisoformat(filing_date)
        except (TypeError, ValueError):
            continue
        accession = Path(filename).stem
        rows.append(
            {
                "cik": cik,
                "company_name_at_filing": company_name,
                "form": form.upper(),
                "filing_date": filed.isoformat(),
                "accession_number": accession,
                "submission_text_url": f"https://www.sec.gov/Archives/{filename}",
                "source_index_url": source_url,
            }
        )
    return pd.DataFrame(rows)


def _load_or_fetch_bytes(
    path: Path, fetch: Callable[[], bytes]
) -> tuple[bytes, bool]:
    if path.exists():
        with gzip.open(path, "rb") as handle:
            return handle.read(), True
    payload = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            zipped.write(payload)
    return payload, False


def download_sec_master_candidates(
    client: SecClient,
    *,
    start: date,
    end: date,
    raw_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frames: list[pd.DataFrame] = []
    raw_paths: list[Path] = []
    cache_hits = 0
    per_quarter: dict[str, int] = {}
    for year, quarter in quarter_keys(start, end):
        key = f"{year}-Q{quarter}"
        url = f"{SEC_MASTER_BASE}/{year}/QTR{quarter}/master.idx"
        raw_path = raw_root / "sec_master" / str(year) / f"QTR{quarter}_master.idx.gz"
        payload, hit = _load_or_fetch_bytes(raw_path, lambda u=url: client.get_bytes(u))
        cache_hits += int(hit)
        raw_paths.append(raw_path)
        frame = parse_master_index(payload, source_url=url)
        per_quarter[key] = len(frame)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        raise ValueError("SEC master indexes returned no candidate forms")
    events = pd.concat(frames, ignore_index=True)
    events = events.loc[
        pd.to_datetime(events["filing_date"]).dt.date.between(start, end)
    ].copy()
    events = events.sort_values(["filing_date", "accession_number"], kind="stable")
    events = events.drop_duplicates("accession_number", keep="last").reset_index(drop=True)
    return events, {
        "quarters": len(per_quarter),
        "cache_hits": cache_hits,
        "candidate_accessions": len(events),
        "per_quarter": per_quarter,
        "raw_paths": raw_paths,
    }


def load_active_reference_cache(cache_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(cache_root.glob("page_*.json.gz")):
        payload = _read_gzip_json(path)
        results = payload.get("results", [])
        if isinstance(results, list):
            rows.extend(row for row in results if isinstance(row, dict))
    if not rows:
        raise ValueError(f"active reference cache is empty: {cache_root}")
    frame = pd.DataFrame(rows)
    frame["reference_status"] = "active_as_of_snapshot"
    return frame


def download_delisted_reference(
    client: MassiveClient,
    *,
    raw_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    raw_paths: list[Path] = []
    cache_hits = 0
    path = "/v3/reference/tickers"
    params: dict[str, Any] = {
        "market": "stocks",
        "type": "CS",
        "active": "false",
        "limit": 1000,
        "sort": "ticker",
        "order": "asc",
    }
    page = 1
    while True:
        raw_path = raw_root / "massive_delisted_reference" / f"page_{page:03d}.json.gz"
        payload, hit = _load_or_fetch(
            raw_path, lambda p=path, q=params: client.get_json(p, params=q)
        )
        raw_paths.append(raw_path)
        cache_hits += int(hit)
        results = payload.get("results", [])
        if isinstance(results, list):
            rows.extend(row for row in results if isinstance(row, dict))
        next_url = payload.get("next_url")
        if not next_url:
            break
        path, params = _next_request(str(next_url))
        page += 1
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("Massive returned no delisted common-stock references")
    frame["reference_status"] = "delisted_reference"
    return frame, {
        "pages": page,
        "rows": len(frame),
        "cache_hits": cache_hits,
        "raw_paths": raw_paths,
    }


def prepare_reference(active: pd.DataFrame, delisted: pd.DataFrame) -> pd.DataFrame:
    reference = pd.concat([active, delisted], ignore_index=True, sort=False)
    reference["cik"] = pd.to_numeric(reference.get("cik"), errors="coerce").astype("Int64")
    reference["ticker"] = reference["ticker"].astype(str).str.upper()
    reference["type"] = reference.get("type", "").astype(str).str.upper()
    reference["primary_exchange"] = reference.get("primary_exchange", "").astype(str).str.upper()
    reference = reference.loc[
        reference["cik"].notna()
        & reference["type"].eq("CS")
        & reference["primary_exchange"].isin(ALLOWED_EXCHANGES)
    ].copy()
    reference["cik"] = reference["cik"].astype(int)
    ordering = {"active_as_of_snapshot": 0, "delisted_reference": 1}
    reference["_status_order"] = reference["reference_status"].map(ordering).fillna(9)
    reference = reference.sort_values(
        ["cik", "ticker", "_status_order"], kind="stable"
    ).drop_duplicates(["cik", "ticker"], keep="first")
    return reference.drop(columns="_status_order").reset_index(drop=True)


def _candidate_class(form: str) -> str:
    if form.startswith("8-K"):
        return "eight_k_pending_item_enrichment"
    if form.startswith("424B5"):
        return "prospectus_supplement_potential_capital_event"
    return "s3_registration_potential_capital_event"


def map_events_to_reference(events: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Explode entity filings to provisional listed common-stock candidates."""

    mapped = events.merge(reference, on="cik", how="inner", suffixes=("", "_reference"))
    if mapped.empty:
        return mapped
    accession_security_counts = mapped.groupby("accession_number")["ticker"].nunique()
    mapped["reference_security_count"] = mapped["accession_number"].map(accession_security_counts)
    mapped["identity_status"] = mapped["reference_security_count"].map(
        lambda count: "PROVISIONAL_SINGLE_CIK_SECURITY" if count == 1 else "AMBIGUOUS_MULTI_SECURITY_CIK"
    )
    mapped["event_candidate_id"] = (
        "SEC_" + mapped["accession_number"].astype(str) + "_" + mapped["ticker"].astype(str)
    )
    mapped["candidate_class"] = mapped["form"].map(_candidate_class)
    mapped["acceptance_time_status"] = "PENDING_SEC_SUBMISSION_ENRICHMENT"
    mapped["filing_item_status"] = mapped["form"].map(
        lambda form: "PENDING_SEC_SUBMISSION_ENRICHMENT" if str(form).startswith("8-K") else "NOT_APPLICABLE"
    )
    mapped["event_date_market_status"] = "PENDING_60_SESSION_PRICE_LIQUIDITY_HISTORY"
    mapped["eligible_for_path_study"] = False
    mapped["schema_version"] = SCHEMA_VERSION
    mapped["promotion_allowed"] = False
    columns = [
        "schema_version", "event_candidate_id", "accession_number", "cik", "ticker",
        "company_name_at_filing", "name", "form", "candidate_class", "filing_date",
        "submission_text_url", "source_index_url", "primary_exchange", "composite_figi",
        "share_class_figi", "reference_status", "reference_security_count", "identity_status",
        "acceptance_time_status", "filing_item_status", "event_date_market_status",
        "eligible_for_path_study", "promotion_allowed",
    ]
    for column in columns:
        if column not in mapped:
            mapped[column] = None
    return mapped[columns].sort_values(
        ["filing_date", "accession_number", "ticker"], kind="stable"
    ).reset_index(drop=True)


def run_index(
    sec_client: SecClient,
    massive_client: MassiveClient,
    *,
    start: date,
    end: date,
    active_reference_cache_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    raw_root = output_root / "raw"
    sec_events, sec_meta = download_sec_master_candidates(
        sec_client, start=start, end=end, raw_root=raw_root
    )
    active = load_active_reference_cache(active_reference_cache_root)
    delisted, delisted_meta = download_delisted_reference(massive_client, raw_root=raw_root)
    reference = prepare_reference(active, delisted)
    mapped = map_events_to_reference(sec_events, reference)

    canonical_root = output_root / "canonical"
    canonical_root.mkdir(parents=True, exist_ok=True)
    output_path = canonical_root / "sec_catalyst_candidate_index.parquet"
    mapped.to_parquet(output_path, index=False)
    source_paths = [*sec_meta.pop("raw_paths"), *delisted_meta.pop("raw_paths")]
    source_paths.extend(sorted(active_reference_cache_root.glob("page_*.json.gz")))
    unique_accessions = int(mapped["accession_number"].nunique()) if len(mapped) else 0
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={
                "start": start.isoformat(),
                "end": end.isoformat(),
                "allowed_forms": sorted(ALLOWED_FORMS),
                "allowed_exchanges": sorted(ALLOWED_EXCHANGES),
                "identity_mapping": "provisional_active_plus_delisted_CIK",
            },
            source_paths=source_paths,
        ),
        "status": "SEC_CANDIDATE_INDEX_READY",
        "sec_master": sec_meta,
        "active_reference_rows": len(active),
        "delisted_reference": delisted_meta,
        "prepared_reference_rows": len(reference),
        "mapped_candidate_rows": len(mapped),
        "mapped_unique_accessions": unique_accessions,
        "mapped_unique_ciks": int(mapped["cik"].nunique()) if len(mapped) else 0,
        "mapped_unique_tickers": int(mapped["ticker"].nunique()) if len(mapped) else 0,
        "form_counts": mapped["form"].value_counts().sort_index().to_dict() if len(mapped) else {},
        "identity_status_counts": mapped["identity_status"].value_counts().to_dict() if len(mapped) else {},
        "pending_enrichments": [
            "SEC_ACCEPTANCE_TIMESTAMP",
            "8K_ITEM_NUMBER",
            "EVENT_DATE_SYMBOL_IDENTITY",
            "EVENT_DATE_60_SESSION_PRICE_AND_LIQUIDITY",
        ],
        "interpretation": "Candidate filings only; no row is yet an eligible market event or trade.",
        "outputs": {"candidate_index": str(output_path)},
        "output_sha256": sha256_file(output_path),
        "promotion_allowed": False,
    }
    report_path = output_root / "sec_catalyst_candidate_index_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--active-reference-cache-root",
        type=Path,
        default=Path("data/equity_research/catalyst_universe/raw/reference/2026-07-22"),
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("data/equity_research/sec_catalyst_index")
    )
    parser.add_argument("--massive-min-interval-seconds", type=float, default=12.1)
    parser.add_argument("--sec-min-interval-seconds", type=float, default=0.21)
    args = parser.parse_args()
    load_dotenv()
    sec_user_agent = os.getenv("SEC_USER_AGENT", "").strip()
    massive_api_key = os.getenv("MASSIVE_API_KEY", "").strip()
    if not sec_user_agent:
        raise SystemExit("SEC_USER_AGENT is missing from the environment or .env")
    if not massive_api_key:
        raise SystemExit("MASSIVE_API_KEY is missing from the environment or .env")
    report = run_index(
        SecClient(sec_user_agent, min_interval_seconds=args.sec_min_interval_seconds),
        MassiveClient(massive_api_key, min_interval_seconds=args.massive_min_interval_seconds),
        start=args.start,
        end=args.end,
        active_reference_cache_root=args.active_reference_cache_root,
        output_root=args.output_root,
    )
    print(json.dumps({
        "status": report["status"],
        "candidate_rows": report["mapped_candidate_rows"],
        "unique_accessions": report["mapped_unique_accessions"],
        "unique_tickers": report["mapped_unique_tickers"],
        "output": report["outputs"]["candidate_index"],
        "report": report["report_path"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
