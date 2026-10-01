# -*- coding: utf-8 -*-
"""Backfill stale COIN-M liquidation snapshots as historical teacher labels."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.binance_vision import closed_daily_range, fetch_zip_bytes, urllib_error  # noqa: E402
from data.liquidation_labels import (  # noqa: E402
    LIQUIDATION_LABEL_DIR,
    aggregate_liquidation_zip,
    atomic_write_parquet,
    liquidation_coverage_report,
    liquidation_output_path,
    liquidation_partition_path,
    merge_liquidation_frames,
    normalize_coinm_symbol,
    read_liquidation_table,
    validate_liquidation_frame,
)


LIQUIDATION_BASE = (
    "https://data.binance.vision/data/futures/cm/daily/liquidationSnapshot"
)
ARCHIVE_START = "2023-06-25"
ARCHIVE_END = "2024-10-14"


def liquidation_url(symbol: str, date: str | pd.Timestamp) -> str:
    key = normalize_coinm_symbol(symbol)
    day = pd.Timestamp(date).strftime("%Y-%m-%d")
    return f"{LIQUIDATION_BASE}/{key}/{key}-liquidationSnapshot-{day}.zip"


def build_from_partitions(
    symbol: str,
    dates: list[pd.Timestamp],
    *,
    context_dir: str | Path = LIQUIDATION_LABEL_DIR,
) -> pd.DataFrame:
    frames = []
    for date in dates:
        path = liquidation_partition_path(symbol, date, context_dir=context_dir)
        if path.exists():
            frames.append(read_liquidation_table(path, symbol=symbol))
    return merge_liquidation_frames(frames, symbol=symbol)


def _fetch_partition(
    symbol: str,
    date: pd.Timestamp,
    path: Path,
) -> tuple[str, str, str | None, int, int]:
    day = date.strftime("%Y-%m-%d")
    try:
        frame, quality = aggregate_liquidation_zip(
            fetch_zip_bytes(liquidation_url(symbol, date)),
            symbol=symbol,
        )
        errors = validate_liquidation_frame(frame)
        if errors:
            return day, "error", "; ".join(errors), 0, 0
        atomic_write_parquet(frame, path)
        return (
            day,
            "fetched",
            None,
            int(quality["raw_rows"]),
            int(quality["duplicate_rows_removed"]),
        )
    except urllib_error.HTTPError as exc:
        return (
            day,
            "missing" if exc.code == 404 else "error",
            None if exc.code == 404 else f"HTTP {exc.code}",
            0,
            0,
        )
    except Exception as exc:  # noqa: BLE001 - resumable partition job
        return day, "error", f"{type(exc).__name__}: {exc}", 0, 0


def update_liquidation_labels(
    symbol: str = "SOL",
    *,
    start_date: str = ARCHIVE_START,
    end_date: str = ARCHIVE_END,
    context_dir: str | Path = LIQUIDATION_LABEL_DIR,
    dry_run: bool = False,
    full: bool = False,
    max_fetch_days: int | None = None,
    workers: int = 8,
) -> dict[str, object]:
    key = normalize_coinm_symbol(symbol)
    dates = closed_daily_range(
        days=1,
        start_date=start_date,
        end_date=end_date,
    )
    paths = [
        liquidation_partition_path(key, day, context_dir=context_dir)
        for day in dates
    ]
    jobs = []
    skipped = 0
    for date, path in zip(dates, paths):
        if path.exists() and not full:
            skipped += 1
            continue
        if max_fetch_days is not None and len(jobs) >= int(max_fetch_days):
            skipped += 1
            continue
        jobs.append((date, path))

    fetched = 0
    raw_rows = 0
    duplicates_removed = 0
    missing_days: list[str] = []
    errors: list[str] = []
    if dry_run:
        fetched = len(jobs)
    elif jobs:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
            futures = [
                executor.submit(_fetch_partition, key, date, path)
                for date, path in jobs
            ]
            for future in as_completed(futures):
                day, status, detail, raw_count, duplicate_count = future.result()
                raw_rows += raw_count
                duplicates_removed += duplicate_count
                if status == "fetched":
                    fetched += 1
                elif status == "missing":
                    missing_days.append(day)
                else:
                    errors.append(f"{day}: {detail}")

    merged = pd.DataFrame()
    output_path = liquidation_output_path(key, context_dir=context_dir)
    if not dry_run:
        merged = build_from_partitions(key, dates, context_dir=context_dir)
        validation_errors = validate_liquidation_frame(merged)
        if validation_errors:
            errors.extend([f"merged: {error}" for error in validation_errors])
        elif not merged.empty:
            atomic_write_parquet(merged, output_path)

    return {
        "symbol": key,
        "context": "coin_m_liquidation_teacher_labels_1h",
        "source": "Binance Vision COIN-M daily liquidationSnapshot",
        "archive_frozen_end": ARCHIVE_END,
        "days_requested": len(dates),
        "start_date": dates[0].strftime("%Y-%m-%d") if dates else None,
        "end_date": dates[-1].strftime("%Y-%m-%d") if dates else None,
        "fetched_days": fetched,
        "skipped_days": skipped,
        "missing_day_count": len(missing_days),
        "missing_days": sorted(missing_days)[:30],
        "error_count": len(errors),
        "errors": errors[:30],
        "raw_rows_downloaded": raw_rows,
        "duplicate_rows_removed": duplicates_removed,
        "workers": max(1, int(workers)),
        "dry_run": bool(dry_run),
        "full": bool(full),
        "output_path": str(output_path),
        "coverage": liquidation_coverage_report(merged) if not dry_run else {},
        "semantics": {
            "teacher_label_only": True,
            "current_signal_ready": False,
            "side_sell_means_long_liquidation": True,
            "notional_uses_contract_size": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--start-date", default=ARCHIVE_START)
    parser.add_argument("--end-date", default=ARCHIVE_END)
    parser.add_argument("--context-dir", default=str(LIQUIDATION_LABEL_DIR))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--max-fetch-days", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-report", default="")
    args = parser.parse_args()
    report = update_liquidation_labels(
        args.symbol,
        start_date=args.start_date,
        end_date=args.end_date,
        context_dir=args.context_dir,
        dry_run=args.dry_run,
        full=args.full,
        max_fetch_days=args.max_fetch_days if args.max_fetch_days > 0 else None,
        workers=args.workers,
    )
    coverage = report.get("coverage", {})
    print(
        f"LIQUIDATION_LABELS_1H | {report['symbol']} | fetched={report['fetched_days']} | "
        f"skipped={report['skipped_days']} | missing={report['missing_day_count']} | "
        f"errors={report['error_count']} | rows={coverage.get('rows', 0)} | "
        f"deduped={report['duplicate_rows_removed']}"
    )
    if args.save_report:
        path = Path(args.save_report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"Saved report: {path}")


if __name__ == "__main__":
    main()
