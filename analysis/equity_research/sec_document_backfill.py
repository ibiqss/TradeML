"""Download and hash SEC primary documents and optional Exhibit 99.1 files."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from html.parser import HTMLParser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import pandas as pd
from dotenv import load_dotenv

from analysis.equity_research.adapters.sec_client import SecClient, SecRequestError
from analysis.equity_research.evidence import artifact_metadata, sha256_bytes, write_json
from analysis.equity_research.xnys import map_acceptance_to_session


SCHEMA_VERSION = "sec_document_backfill_v1"
EVENT_SCHEMA_VERSION = "equity_event_record_v1"


class _FilingTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_row = False
        self.in_cell = False
        self.cells: list[str] = []
        self.hrefs: list[str] = []
        self.rows: list[tuple[list[str], list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "tr":
            self.in_row, self.cells, self.hrefs = True, [], []
        elif self.in_row and tag.lower() in {"td", "th"}:
            self.in_cell = True
            self.cells.append("")
        elif self.in_row and tag.lower() == "a":
            href = dict(attrs).get("href")
            if href:
                self.hrefs.append(href)

    def handle_data(self, data: str) -> None:
        if self.in_row and self.in_cell and self.cells:
            self.cells[-1] += data

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"td", "th"}:
            self.in_cell = False
        elif tag.lower() == "tr" and self.in_row:
            self.rows.append(([cell.strip() for cell in self.cells], list(self.hrefs)))
            self.in_row = False


def parse_exhibit_991_links(index_html: bytes, index_url: str) -> list[dict[str, str]]:
    parser = _FilingTableParser()
    parser.feed(index_html.decode("utf-8", errors="replace"))
    found: list[dict[str, str]] = []
    for cells, hrefs in parser.rows:
        joined = " ".join(cells).upper().replace(" ", "")
        if "EX-99.1" not in joined or not hrefs:
            continue
        href = next((item for item in hrefs if not item.lower().endswith(".txt")), hrefs[0])
        found.append({"type": "EX-99.1", "url": urljoin(index_url, href)})
    return sorted({row["url"]: row for row in found}.values(), key=lambda row: row["url"])


def _load_or_fetch(client: SecClient, url: str, path: Path) -> tuple[bytes, bool]:
    if path.exists():
        with gzip.open(path, "rb") as handle:
            return handle.read(), True
    payload = client.get_bytes(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as handle:
        handle.write(payload)
    return payload, False


def _safe_name(url: str) -> str:
    return url.rsplit("/", 1)[-1].split("?", 1)[0].replace("\\", "_") or "document.bin"


def backfill_sec_documents(
    client: SecClient,
    *,
    event_index_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    events = pd.read_parquet(event_index_path).sort_values(
        ["accepted_at_utc", "accession_number"], kind="stable"
    )
    raw_root = output_root / "raw"
    canonical_root = output_root / "canonical"
    canonical_path = canonical_root / "sec_8k_item_202_events.parquet"
    existing_ingested: dict[str, str] = {}
    if canonical_path.exists():
        existing = pd.read_parquet(canonical_path)
        if {"accession_number", "ingested_at_utc"}.issubset(existing.columns):
            existing_ingested = dict(zip(existing["accession_number"].astype(str), existing["ingested_at_utc"].astype(str)))
    run_ingested_at = datetime.now(timezone.utc).isoformat()
    canonical_rows: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for row in events.to_dict("records"):
        accession = str(row["accession_number"])
        compact = accession.replace("-", "")
        cik = int(row["cik"])
        base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{compact}/"
        index_url = f"{base}{accession}-index.html"
        event_dir = raw_root / accession
        primary_url = str(row["document_url"])
        try:
            index_bytes, index_cache = _load_or_fetch(
                client, index_url, event_dir / "filing-index.html.gz"
            )
            primary_bytes, primary_cache = _load_or_fetch(
                client, primary_url, event_dir / f"primary-{_safe_name(primary_url)}.gz"
            )
        except (SecRequestError, OSError) as exc:
            failures.append({"accession_number": accession, "reason": type(exc).__name__})
            continue

        exhibits: list[dict[str, Any]] = []
        exhibit_failures: list[str] = []
        for position, exhibit in enumerate(parse_exhibit_991_links(index_bytes, index_url), start=1):
            url = exhibit["url"]
            try:
                content, cache_hit = _load_or_fetch(
                    client, url, event_dir / f"exhibit-99-1-{position}-{_safe_name(url)}.gz"
                )
                exhibits.append(
                    {"type": "EX-99.1", "url": url, "sha256": sha256_bytes(content), "cache_hit": cache_hit}
                )
            except (SecRequestError, OSError):
                exhibit_failures.append(url)

        timing = map_acceptance_to_session(str(row["accepted_at_utc"]))
        primary_hash = sha256_bytes(primary_bytes)
        canonical_exhibits = [
            {key: value for key, value in exhibit.items() if key != "cache_hit"} for exhibit in exhibits
        ]
        canonical_rows.append(
            {
                **row,
                "schema_version": EVENT_SCHEMA_VERSION,
                "event_id": f"SEC_{accession}",
                "event_version": 1,
                "published_at_utc": row["accepted_at_utc"],
                "received_at_utc": row["accepted_at_utc"],
                "received_at_mode": "source_dissemination_proxy",
                "ingested_at_utc": existing_ingested.get(accession, run_ingested_at),
                "effective_session_date": timing.decision_session,
                "decision_session": timing.decision_session,
                "cutoff_at_utc": timing.cutoff_at_utc,
                "decision_at_utc": timing.decision_at_utc,
                "entry_at_utc": timing.entry_at_utc,
                "timing_bucket": timing.timing_bucket,
                "eligibility_status": timing.eligibility_status,
                "missing_data_reason": timing.missing_data_reason,
                "content_sha256": primary_hash,
                "filing_index_sha256": sha256_bytes(index_bytes),
                "exhibit_99_1_status": "FOUND" if exhibits else "MISSING",
                "exhibit_99_1_count": len(exhibits),
                "exhibit_99_1_manifest_json": json.dumps(canonical_exhibits, sort_keys=True),
                "exhibit_99_1_failures_json": json.dumps(exhibit_failures, sort_keys=True),
                "canonical_event_ready": True,
                "promotion_allowed": False,
                "source": {
                    "provider": "SEC_EDGAR", "document_id": accession,
                    "source_url": primary_url, "content_sha256": primary_hash,
                },
                "payload": {
                    "fiscal_period": row.get("report_date"), "timing_bucket": timing.timing_bucket,
                    "is_amendment": False, "filing_item": "2.02",
                    "exhibit": "99.1" if exhibits else None,
                },
            }
        )
        manifest.append(
            {
                "accession_number": accession,
                "index_url": index_url,
                "index_sha256": sha256_bytes(index_bytes),
                "index_cache_hit": index_cache,
                "primary_url": primary_url,
                "primary_sha256": primary_hash,
                "primary_cache_hit": primary_cache,
                "exhibits": exhibits,
                "missing_exhibit_99_1": not exhibits,
            }
        )

    canonical = pd.DataFrame(canonical_rows)
    if not canonical.empty:
        canonical = canonical.sort_values(["accepted_at_utc", "accession_number"], kind="stable")
    canonical_root.mkdir(parents=True, exist_ok=True)
    canonical.to_parquet(canonical_path, index=False)
    manifest_path = output_root / "document_hash_manifest.json"
    parameters = {"event_index": str(event_index_path), "ordering": "oldest_first"}
    manifest_payload = {
        **artifact_metadata(
            schema_version="sec_document_hash_manifest_v1", parameters=parameters,
            source_paths=[event_index_path],
        ),
        "documents": manifest,
        "missing_data_reasons": failures,
    }
    write_json(manifest_path, manifest_payload)
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION, parameters=parameters, source_paths=[event_index_path]
        ),
        "input_events": int(len(events)),
        "canonical_events": int(len(canonical)),
        "primary_document_download_rate": (len(canonical) / len(events)) if len(events) else 0.0,
        "primary_document_acceptance_pass": len(canonical) == len(events) and len(events) > 0,
        "missing_exhibit_99_1_events": [row["accession_number"] for row in manifest if row["missing_exhibit_99_1"]],
        "accession_duplicates": int(canonical.duplicated("accession_number").sum()) if not canonical.empty else 0,
        "failures": failures,
        "missing_data_reasons": failures,
        "outputs": {"canonical_events": str(canonical_path), "hash_manifest": str(manifest_path)},
        "overall_status": "PASS" if len(canonical) == len(events) and not canonical.empty else "FAIL",
    }
    report_path = output_root / "sec_document_backfill_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-index", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("data/equity_research/sec_documents"))
    parser.add_argument("--min-interval-seconds", type=float, default=0.21)
    args = parser.parse_args()
    load_dotenv()
    user_agent = os.getenv("SEC_USER_AGENT", "").strip()
    if not user_agent:
        raise SystemExit("SEC_USER_AGENT is missing from the environment or .env")
    report = backfill_sec_documents(
        SecClient(user_agent, min_interval_seconds=args.min_interval_seconds),
        event_index_path=args.event_index,
        output_root=args.output_root,
    )
    print(json.dumps({"status": report["overall_status"], "outputs": report["outputs"], "report": report["report_path"]}, indent=2))
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
