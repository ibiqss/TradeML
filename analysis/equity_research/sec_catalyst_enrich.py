"""Incrementally enrich SEC catalyst candidates from per-CIK submissions JSON."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from analysis.equity_research.adapters.sec_client import SecClient, SecRequestError, SharedSecRateLimiter
from analysis.equity_research.evidence import artifact_metadata, stable_json_bytes, write_json
from analysis.equity_research.xnys import map_acceptance_to_session


SCHEMA_VERSION = "sec_catalyst_submission_enrichment_v1"
TARGET_8K_ITEMS = {"1.01", "2.01", "2.02", "3.02", "7.01", "8.01"}
SUBMISSION_FIELDS = (
    "accessionNumber",
    "filingDate",
    "reportDate",
    "acceptanceDateTime",
    "form",
    "items",
    "primaryDocument",
    "primaryDocDescription",
)


def _write_gzip_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
            zipped.write(stable_json_bytes(payload))


def _read_gzip_json(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rb") as handle:
        payload = json.loads(handle.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"cached SEC submissions payload is not an object: {path}")
    return payload


def _load_or_fetch_json(client: SecClient, url: str, path: Path) -> tuple[dict[str, Any], bool]:
    if path.exists():
        return _read_gzip_json(path), True
    error: SecRequestError | None = None
    for attempt in range(3):
        try:
            payload = client.get_json(url)
            break
        except SecRequestError as exc:
            error = exc
            if attempt < 2:
                time.sleep(2 ** attempt)
    else:
        assert error is not None
        raise error
    _write_gzip_json(path, payload)
    return payload, False


def extract_submission_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract aligned filing arrays from a main or historical submissions file."""

    recent = payload.get("filings", {}).get("recent") if "filings" in payload else payload
    if not isinstance(recent, dict):
        return []
    arrays = {field: recent.get(field, []) for field in SUBMISSION_FIELDS}
    accessions = arrays["accessionNumber"]
    if not isinstance(accessions, list) or not accessions:
        return []
    count = len(accessions)
    rows: list[dict[str, Any]] = []
    for index in range(count):
        row = {
            field: (
                arrays[field][index]
                if isinstance(arrays[field], list) and index < len(arrays[field])
                else None
            )
            for field in SUBMISSION_FIELDS
        }
        accession = str(row.get("accessionNumber") or "").strip()
        if accession:
            rows.append(row)
    return rows


def _overlaps(file_row: dict[str, Any], start: date, end: date) -> bool:
    try:
        file_start = date.fromisoformat(str(file_row.get("filingFrom")))
        file_end = date.fromisoformat(str(file_row.get("filingTo")))
    except ValueError:
        return True
    return file_start <= end and file_end >= start


def _item_codes(items: Any) -> list[str]:
    text = str(items or "").replace(";", ",")
    return sorted({part.strip() for part in text.split(",") if part.strip()})


def _catalyst_labels(form: str, matched_items: list[str]) -> list[str]:
    labels: set[str] = set()
    if form.startswith("424B5"):
        labels.add("prospectus_supplement_potential_capital_event")
    elif form.startswith("S-3"):
        labels.add("s3_registration_potential_capital_event")
    item_labels = {
        "1.01": "material_agreement",
        "2.01": "acquisition_or_disposition",
        "2.02": "earnings_or_guidance",
        "3.02": "unregistered_sale_or_dilution",
        "7.01": "regulation_fd_disclosure",
        "8.01": "other_material_update",
    }
    labels.update(item_labels[item] for item in matched_items if item in item_labels)
    return sorted(labels)


def enrich_one_cik(
    client: SecClient,
    *,
    cik: int,
    targets: pd.DataFrame,
    start: date,
    end: date,
    raw_root: Path,
) -> pd.DataFrame:
    cik_key = f"CIK{cik:010d}"
    main_url = f"https://data.sec.gov/submissions/{cik_key}.json"
    main_payload, _ = _load_or_fetch_json(
        client, main_url, raw_root / cik_key / "submissions.json.gz"
    )
    rows = extract_submission_rows(main_payload)
    target_accessions = set(targets["accession_number"].astype(str))
    found = {str(row["accessionNumber"]): row for row in rows if str(row["accessionNumber"]) in target_accessions}

    missing = target_accessions.difference(found)
    historical_files = main_payload.get("filings", {}).get("files", [])
    if missing and isinstance(historical_files, list):
        for file_row in historical_files:
            if not isinstance(file_row, dict) or not _overlaps(file_row, start, end):
                continue
            name = str(file_row.get("name") or "").strip()
            if not name:
                continue
            url = f"https://data.sec.gov/submissions/{name}"
            payload, _ = _load_or_fetch_json(
                client, url, raw_root / cik_key / f"historical_{name}.gz"
            )
            for row in extract_submission_rows(payload):
                accession = str(row["accessionNumber"])
                if accession in missing:
                    found[accession] = row
            missing = target_accessions.difference(found)
            if not missing:
                break

    output: list[dict[str, Any]] = []
    target_forms = dict(zip(targets["accession_number"].astype(str), targets["form"].astype(str)))
    for accession in sorted(target_accessions):
        row = found.get(accession)
        expected_form = target_forms[accession]
        if row is None:
            output.append({
                "accession_number": accession,
                "cik": cik,
                "expected_form": expected_form,
                "enrichment_status": "MISSING_FROM_SUBMISSIONS",
                "sec_acceptance_status": "MISSING",
                "is_target_catalyst": False,
            })
            continue
        form = str(row.get("form") or expected_form).upper()
        items = _item_codes(row.get("items"))
        matched_items = sorted(TARGET_8K_ITEMS.intersection(items)) if form.startswith("8-K") else []
        is_target = bool(matched_items) if form.startswith("8-K") else form.startswith(("S-3", "424B5"))
        accepted = pd.to_datetime(row.get("acceptanceDateTime"), utc=True, errors="coerce")
        accepted_text = None if pd.isna(accepted) else accepted.isoformat()
        timing = map_acceptance_to_session(accepted) if accepted_text else None
        output.append({
            "accession_number": accession,
            "cik": cik,
            "expected_form": expected_form,
            "sec_form": form,
            "sec_filing_date": row.get("filingDate"),
            "report_date": row.get("reportDate"),
            "accepted_at_utc": accepted_text,
            "primary_document": row.get("primaryDocument"),
            "primary_document_description": row.get("primaryDocDescription"),
            "all_8k_items_json": json.dumps(items),
            "matched_catalyst_items_json": json.dumps(matched_items),
            "catalyst_labels_json": json.dumps(_catalyst_labels(form, matched_items)),
            "is_target_catalyst": is_target,
            "enrichment_status": "MATCHED",
            "sec_acceptance_status": "FOUND" if accepted_text else "MISSING",
            "decision_session": timing.decision_session if timing else None,
            "timing_bucket": timing.timing_bucket if timing else None,
            "timing_eligibility_status": timing.eligibility_status if timing else "EXCLUDED",
            "timing_exclusion_reason": timing.missing_data_reason if timing else "MISSING_ACCEPTANCE_TIME",
            "cutoff_at_utc": timing.cutoff_at_utc if timing else None,
            "decision_at_utc": timing.decision_at_utc if timing else None,
        })
    frame = pd.DataFrame(output)
    frame["schema_version"] = SCHEMA_VERSION
    frame["promotion_allowed"] = False
    return frame


def _event_status(row: pd.Series) -> str:
    if pd.isna(row.get("enrichment_status")):
        return "PENDING_SEC_SUBMISSION_ENRICHMENT"
    if row.get("enrichment_status") != "MATCHED":
        return "EXCLUDED_MISSING_SEC_SUBMISSION_METADATA"
    if not bool(row.get("is_target_catalyst")):
        return "EXCLUDED_NO_TARGET_8K_ITEM"
    if row.get("timing_eligibility_status") != "ELIGIBLE":
        return "EXCLUDED_EVENT_TIMING"
    return "PENDING_EVENT_DATE_MARKET_HISTORY"


def run_enrichment(
    client: SecClient,
    *,
    candidate_index_path: Path,
    start: date,
    end: date,
    output_root: Path,
    max_ciks: int,
    workers: int = 1,
    client_factory: Any | None = None,
) -> dict[str, Any]:
    candidates = pd.read_parquet(candidate_index_path)
    unique_targets = candidates[["cik", "accession_number", "form"]].drop_duplicates()
    by_cik_root = output_root / "canonical" / "by_cik"
    completed = {
        int(path.stem.replace("CIK", ""))
        for path in by_cik_root.glob("CIK*.parquet")
        if path.stem.replace("CIK", "").isdigit()
    }
    all_ciks = sorted(int(value) for value in unique_targets["cik"].unique())
    pending = [cik for cik in all_ciks if cik not in completed]
    selected = pending[:max(0, max_ciks)]
    by_cik_root.mkdir(parents=True, exist_ok=True)
    def process(cik: int, worker_client: SecClient) -> None:
        targets = unique_targets.loc[unique_targets["cik"] == cik]
        frame = enrich_one_cik(
            worker_client,
            cik=cik,
            targets=targets,
            start=start,
            end=end,
            raw_root=output_root / "raw" / "submissions",
        )
        frame.to_parquet(by_cik_root / f"CIK{cik:010d}.parquet", index=False)

    worker_count = max(1, int(workers))
    if worker_count == 1:
        for cik in selected:
            process(cik, client)
    else:
        if client_factory is None:
            raise ValueError("client_factory is required when workers > 1")
        local = threading.local()

        def parallel_process(cik: int) -> None:
            if not hasattr(local, "client"):
                local.client = client_factory()
            process(cik, local.client)

        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            list(pool.map(parallel_process, selected))

    parts = [pd.read_parquet(path) for path in sorted(by_cik_root.glob("CIK*.parquet"))]
    enrichment = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    merge_columns = [column for column in enrichment.columns if column not in {"cik", "schema_version", "promotion_allowed"}]
    if enrichment.empty:
        enriched = candidates.copy()
    else:
        enriched = candidates.merge(
            enrichment[["cik", *merge_columns]],
            on=["cik", "accession_number"],
            how="left",
        )
    enriched["event_eligibility_status"] = enriched.apply(_event_status, axis=1)
    enriched["eligible_for_path_study"] = False
    enriched["schema_version"] = SCHEMA_VERSION
    enriched["promotion_allowed"] = False
    output_path = output_root / "canonical" / "sec_catalyst_enriched_index.parquet"
    enriched.to_parquet(output_path, index=False)

    completed_after = len(completed) + len(selected)
    status_counts = enriched["event_eligibility_status"].value_counts().to_dict()
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={
                "start": start.isoformat(), "end": end.isoformat(), "max_ciks_this_run": max_ciks,
                "target_8k_items": sorted(TARGET_8K_ITEMS), "workers": worker_count,
            },
            source_paths=[candidate_index_path],
        ),
        "status": "COMPLETE" if completed_after == len(all_ciks) else "PARTIAL_RESUMABLE",
        "total_ciks": len(all_ciks),
        "ciks_processed_this_run": len(selected),
        "ciks_completed": completed_after,
        "ciks_remaining": len(all_ciks) - completed_after,
        "candidate_rows": len(enriched),
        "enriched_unique_accessions": int(enrichment["accession_number"].nunique()) if len(enrichment) else 0,
        "event_status_counts": status_counts,
        "pending_market_history_rows": int(status_counts.get("PENDING_EVENT_DATE_MARKET_HISTORY", 0)),
        "interpretation": "Submission metadata enrichment only; market eligibility and path-study eligibility remain false.",
        "outputs": {"enriched_candidate_index": str(output_path), "by_cik_root": str(by_cik_root)},
        "promotion_allowed": False,
    }
    report_path = output_root / "sec_catalyst_enrichment_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-index",
        type=Path,
        default=Path("data/equity_research/sec_catalyst_index/canonical/sec_catalyst_candidate_index.parquet"),
    )
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--max-ciks", type=int, default=250)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sec-requests-per-second", type=float, default=6.5)
    parser.add_argument(
        "--output-root", type=Path, default=Path("data/equity_research/sec_catalyst_enrichment")
    )
    parser.add_argument("--sec-min-interval-seconds", type=float, default=0.21)
    args = parser.parse_args()
    load_dotenv()
    user_agent = os.getenv("SEC_USER_AGENT", "").strip()
    if not user_agent:
        raise SystemExit("SEC_USER_AGENT is missing from the environment or .env")
    limiter = SharedSecRateLimiter(args.sec_requests_per_second)

    def client_factory() -> SecClient:
        return SecClient(
            user_agent,
            min_interval_seconds=args.sec_min_interval_seconds,
            shared_rate_limiter=limiter,
        )

    report = run_enrichment(
        client_factory(),
        candidate_index_path=args.candidate_index,
        start=args.start,
        end=args.end,
        output_root=args.output_root,
        max_ciks=args.max_ciks,
        workers=args.workers,
        client_factory=client_factory,
    )
    print(json.dumps({
        "status": report["status"],
        "ciks_completed": report["ciks_completed"],
        "ciks_remaining": report["ciks_remaining"],
        "enriched_unique_accessions": report["enriched_unique_accessions"],
        "pending_market_history_rows": report["pending_market_history_rows"],
        "output": report["outputs"]["enriched_candidate_index"],
        "report": report["report_path"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
