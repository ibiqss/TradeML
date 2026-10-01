"""Small-pilot KAP public-page backfill into canonical BIST event records."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analysis.bist_research.adapters.kap_public import (
    KapDisclosureSummary,
    KapPublicClient,
    classify_event_type,
    normalize_symbol,
)
from analysis.bist_research.datasets.canonical_events import build_kap_event
from analysis.equity_research.evidence import artifact_metadata, sha256_file, write_json


SCHEMA_VERSION = "kap_public_backfill_report_v1"


def _published_utc(local_value: str) -> str:
    stamp = pd.Timestamp(datetime.strptime(local_value, "%d.%m.%Y %H:%M:%S"))
    return stamp.tz_localize("Europe/Istanbul").tz_convert("UTC").isoformat()


def _is_issuer_disclosure(item: KapDisclosureSummary, symbol: str) -> bool:
    """Keep company disclosures; exchange notices are a separate future stream."""

    if not item.stock_code:
        return False
    tokens = {
        normalize_symbol(token)
        for token in item.stock_code.split(",")
        if token.strip()
    }
    return symbol in tokens


def run_backfill(
    *,
    symbols: list[str],
    output_root: Path,
    limit_per_symbol: int = 3,
    min_interval_seconds: float = 10.0,
    max_network_requests: int = 25,
) -> dict[str, Any]:
    if not 1 <= limit_per_symbol <= 25:
        raise ValueError("public pilot limit_per_symbol must be between 1 and 25")
    normalized_symbols = sorted({normalize_symbol(symbol) for symbol in symbols})
    if not normalized_symbols:
        raise ValueError("at least one symbol is required")

    output_root = Path(output_root)
    raw_root = output_root / "raw" / "kap_public"
    canonical_root = output_root / "canonical"
    report_root = output_root / "reports"
    client = KapPublicClient(
        raw_root,
        min_interval_seconds=min_interval_seconds,
        max_network_requests=max_network_requests,
    )

    records: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []
    source_paths: list[Path] = []
    cache_hits = 0
    network_fetches = 0

    company_index = client.fetch_company_index()
    source_paths.append(company_index.path)
    cache_hits += int(company_index.cache_hit)
    network_fetches += int(not company_index.cache_hit)

    for symbol in normalized_symbols:
        search_result, summaries = client.fetch_disclosure_search(symbol)
        source_paths.append(search_result.path)
        cache_hits += int(search_result.cache_hit)
        network_fetches += int(not search_result.cache_hit)
        selected = [
            item for item in summaries if _is_issuer_disclosure(item, symbol)
        ][:limit_per_symbol]
        if not selected:
            missing.append({"symbol": symbol, "reason": "NO_PUBLIC_30_DAY_DISCLOSURES"})
            continue
        for summary in selected:
            document = client.fetch_disclosure_document(summary.disclosure_index)
            source_paths.append(document.path)
            cache_hits += int(document.cache_hit)
            network_fetches += int(not document.cache_hit)
            published_at = _published_utc(summary.publish_date_local)
            record = build_kap_event(
                document_id=str(summary.disclosure_index),
                event_type=classify_event_type(
                    summary.title, summary.summary, summary.disclosure_class
                ),
                security_id=f"BIST:{symbol}",
                symbol=symbol,
                published_at=published_at,
                received_at=published_at,
                ingested_at=document.fetched_at_utc,
                content_sha256=document.sha256,
                disclosure_type=summary.disclosure_class or "UNKNOWN",
                subject=summary.title,
                summary=summary.summary,
                source_url=summary.source_url,
                is_update=bool(summary.is_changed),
                is_correction=False,
                attachment_count=summary.attachment_count,
                extra_payload={
                    "company_title": summary.company_title,
                    "kap_is_late": summary.is_late,
                    "received_at_semantics": "source_dissemination_proxy",
                    "public_access_scope": "RECENT_RESULT_PAGE_PILOT",
                    "issuer_disclosure_only": True,
                },
            )
            records.append(record)

    records.sort(key=lambda row: (row["published_at_utc"], row["event_id"]))
    canonical_root.mkdir(parents=True, exist_ok=True)
    canonical_path = canonical_root / "kap_events.jsonl"
    canonical_bytes = b"".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n"
        for row in records
    )
    canonical_path.write_bytes(canonical_bytes)

    source_manifest = {
        str(path): sha256_file(path) for path in sorted(set(source_paths)) if path.exists()
    }
    report = artifact_metadata(
        schema_version=SCHEMA_VERSION,
        parameters={
            "symbols": normalized_symbols,
            "limit_per_symbol": limit_per_symbol,
            "min_interval_seconds": min_interval_seconds,
            "max_network_requests": max_network_requests,
            "access_policy": "LOW_VOLUME_PUBLIC_PAGE_PILOT_ONLY",
        },
        source_paths=source_paths,
    )
    report.update(
        {
            "event_count": len(records),
            "symbols_with_events": sorted({row["symbol_as_of_event"] for row in records}),
            "event_type_counts": {
                event_type: sum(row["event_type"] == event_type for row in records)
                for event_type in sorted({row["event_type"] for row in records})
            },
            "missing": missing,
            "cache_hits": cache_hits,
            "network_fetches": network_fetches,
            "canonical_path": str(canonical_path),
            "canonical_sha256": sha256_file(canonical_path),
            "source_manifest": source_manifest,
            "historical_backfill_complete": False,
            "historical_backfill_blocker": (
                "KAP directs high-density access to its contracted data-distribution API"
            ),
        }
    )
    write_json(report_root / "kap_public_backfill_report.json", report)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data/bist_research"))
    parser.add_argument("--limit-per-symbol", type=int, default=3)
    parser.add_argument("--min-interval-seconds", type=float, default=10.0)
    parser.add_argument("--max-network-requests", type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = run_backfill(
        symbols=args.symbols,
        output_root=args.output_root,
        limit_per_symbol=args.limit_per_symbol,
        min_interval_seconds=args.min_interval_seconds,
        max_network_requests=args.max_network_requests,
    )
    print(
        json.dumps(
            {
                "event_count": report["event_count"],
                "event_type_counts": report["event_type_counts"],
                "network_fetches": report["network_fetches"],
                "cache_hits": report["cache_hits"],
                "canonical_path": report["canonical_path"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
