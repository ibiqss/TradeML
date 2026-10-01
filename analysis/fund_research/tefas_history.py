"""Backfill daily TEFAS NAV history with resumable raw caching.

This is the second data step after ``tefas_snapshot``.  It deliberately keeps
the complete requested universe; ranking and portfolio construction happen in
a later module after KAP/Ziraat enrichment.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .tefas_snapshot import (
    INFO_FIELDS,
    INFO_URL,
    build_payload,
    sha256_bytes,
    split_date_range,
    _canonical_rows,
    _fetch_json,
)


def backfill_history(
    *,
    start: date,
    end: date,
    kinds: tuple[str, ...],
    output_dir: Path,
    sleep_seconds: float = 13.0,
    timeout: int = 30,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Backfill a date range, resuming from raw cache files."""

    if start > end:
        raise ValueError("start date cannot be after end date")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw_history"
    raw_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()
    chunks = split_date_range(start, end)
    report: dict[str, Any] = {
        "schema_version": "tefas_nav_history_v1",
        "generated_at_utc": generated_at,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "kinds": list(kinds),
        "chunk_count_per_kind": len(chunks),
        "rate_limit_sleep_seconds": sleep_seconds,
        "dry_run": dry_run,
        "promotion_allowed": False,
        "decision": "AUDIT_ONLY",
        "errors": [],
        "coverage": {},
    }
    if dry_run:
        report["planned_requests"] = [
            {
                "kind": kind,
                "start": chunk_start.isoformat(),
                "end": chunk_end.isoformat(),
                "url": INFO_URL,
            }
            for kind in kinds
            for chunk_start, chunk_end in chunks
        ]
        path = output_dir / "tefas_nav_history_v1_dry_run.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    all_rows: list[dict[str, Any]] = []
    for kind in kinds:
        kind_rows: list[dict[str, Any]] = []
        kind_stats = {"chunks": len(chunks), "cache_hits": 0, "network_calls": 0, "rows": 0, "errors": []}
        for index, (chunk_start, chunk_end) in enumerate(chunks):
            cache_path = raw_dir / f"{kind}_{chunk_start.isoformat()}_{chunk_end.isoformat()}.json"
            try:
                if cache_path.exists():
                    raw = cache_path.read_bytes()
                    decoded = json.loads(raw.decode("utf-8"))
                    kind_stats["cache_hits"] += 1
                else:
                    payload = build_payload(chunk_start, chunk_end, kind)
                    raw, decoded = _fetch_json(INFO_URL, payload, timeout)
                    cache_path.write_bytes(raw)
                    kind_stats["network_calls"] += 1
                    if sleep_seconds and index < len(chunks) - 1:
                        time.sleep(sleep_seconds)
                message = decoded.get("errorMessage") or decoded.get("errorCode")
                if message and "veri bulunamadı" not in str(message).lower() and "out of bounds" not in str(message).lower():
                    raise RuntimeError(str(message))
                rows = decoded.get("resultList") or []
                normalized = _canonical_rows(
                    rows,
                    kind=kind,
                    source_url=INFO_URL,
                    retrieved_at=generated_at,
                    raw_sha256=sha256_bytes(raw),
                    fields=INFO_FIELDS,
                )
                for row in normalized:
                    row["history_schema_version"] = "tefas_nav_history_v1"
                    row["history_start_date"] = start.isoformat()
                    row["history_end_date"] = end.isoformat()
                kind_rows.extend(normalized)
                kind_stats["rows"] += len(normalized)
            except Exception as exc:
                kind_stats["errors"].append({"chunk_start": chunk_start.isoformat(), "chunk_end": chunk_end.isoformat(), "error": str(exc)})
        all_rows.extend(kind_rows)
        report["coverage"][kind] = kind_stats

    if all_rows:
        frame = pd.DataFrame(all_rows).drop_duplicates(subset=["kind", "date", "fund_code"], keep="last")
        frame = frame.sort_values(["kind", "date", "fund_code"], na_position="last")
        artifact = output_dir / "tefas_nav_history_v1.parquet"
        frame.to_parquet(artifact, index=False)
        report["artifact"] = str(artifact)
        report["rows"] = int(len(frame))
        report["funds"] = int(frame["fund_code"].nunique())
        report["date_count"] = int(frame["date"].nunique())
    else:
        report["artifact"] = None
        report["rows"] = 0
        report["funds"] = 0
        report["date_count"] = 0

    report["missing_data_reasons"] = [
        "history does not establish current Ziraat eligibility",
        "NAV history alone does not include official fee/tax/valör terms",
        "funds that merged or closed require lifecycle enrichment before ranking",
    ]
    path = output_dir / "tefas_nav_history_v1_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--kinds", nargs="+", default=["YAT", "BYF"])
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/history"))
    parser.add_argument("--sleep-seconds", type=float, default=13.0)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    report = backfill_history(
        start=date.fromisoformat(args.start),
        end=date.fromisoformat(args.end),
        kinds=tuple(args.kinds),
        output_dir=args.output_dir,
        sleep_seconds=args.sleep_seconds,
        timeout=args.timeout,
        dry_run=args.dry_run,
    )
    print(json.dumps({"decision": report["decision"], "rows": report.get("rows", 0), "report": str(args.output_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
