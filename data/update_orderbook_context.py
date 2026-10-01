# -*- coding: utf-8 -*-
"""Backfill Binance Vision USD-M bookDepth into compact 1h context."""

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
from data.orderbook_context import (  # noqa: E402
    ORDERBOOK_CONTEXT_DIR,
    aggregate_bookdepth_zip,
    atomic_write_parquet,
    bookdepth_coverage_report,
    bookdepth_output_path,
    bookdepth_partition_path,
    merge_bookdepth_frames,
    read_bookdepth_table,
    validate_bookdepth_frame,
)
from data.microstructure import normalize_symbol  # noqa: E402


BOOKDEPTH_BASE = "https://data.binance.vision/data/futures/um/daily/bookDepth"


def bookdepth_url(symbol: str, date: str | pd.Timestamp) -> str:
    key = normalize_symbol(symbol)
    day = pd.Timestamp(date).strftime("%Y-%m-%d")
    return f"{BOOKDEPTH_BASE}/{key}/{key}-bookDepth-{day}.zip"


def build_from_partitions(
    symbol: str,
    dates: list[pd.Timestamp] | None = None,
    *,
    context_dir: str | Path = ORDERBOOK_CONTEXT_DIR,
) -> pd.DataFrame:
    frames = []
    if dates is None:
        key = normalize_symbol(symbol)
        paths = sorted(
            (Path(context_dir) / "daily_bookdepth_1h" / key).glob("*.parquet")
        )
    else:
        paths = [
            bookdepth_partition_path(symbol, date, context_dir=context_dir)
            for date in dates
        ]
    for path in paths:
        if path.exists():
            frames.append(read_bookdepth_table(path, symbol=symbol))
    return merge_bookdepth_frames(frames, symbol=symbol)


def _fetch_partition(
    symbol: str,
    date: pd.Timestamp,
    path: Path,
) -> tuple[str, str, str | None]:
    day = date.strftime("%Y-%m-%d")
    try:
        frame = aggregate_bookdepth_zip(
            fetch_zip_bytes(bookdepth_url(symbol, date)),
            symbol=symbol,
        )
        errors = validate_bookdepth_frame(frame)
        if errors:
            return day, "error", "; ".join(errors)
        atomic_write_parquet(frame, path)
        return day, "fetched", None
    except urllib_error.HTTPError as exc:
        return (day, "missing", None) if exc.code == 404 else (day, "error", f"HTTP {exc.code}")
    except Exception as exc:  # noqa: BLE001 - resumable partition job
        return day, "error", f"{type(exc).__name__}: {exc}"


def update_orderbook_context(
    symbol: str = "SOL",
    *,
    days: int = 1275,
    start_date: str | None = None,
    end_date: str | None = None,
    context_dir: str | Path = ORDERBOOK_CONTEXT_DIR,
    dry_run: bool = False,
    full: bool = False,
    max_fetch_days: int | None = None,
    workers: int = 8,
) -> dict[str, object]:
    key = normalize_symbol(symbol)
    dates = closed_daily_range(
        days=days,
        start_date=start_date,
        end_date=end_date,
    )
    paths = [bookdepth_partition_path(key, day, context_dir=context_dir) for day in dates]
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
                day, status, detail = future.result()
                if status == "fetched":
                    fetched += 1
                elif status == "missing":
                    missing_days.append(day)
                else:
                    errors.append(f"{day}: {detail}")

    merged = pd.DataFrame()
    output_path = bookdepth_output_path(key, context_dir=context_dir)
    if not dry_run:
        # Incremental refreshes must preserve every durable historical
        # partition instead of replacing canonical history with the request.
        merged = build_from_partitions(key, None, context_dir=context_dir)
        validation_errors = validate_bookdepth_frame(merged)
        if validation_errors:
            errors.extend([f"merged: {error}" for error in validation_errors])
        elif not merged.empty:
            atomic_write_parquet(merged, output_path)

    return {
        "symbol": key,
        "context": "usd_m_bookdepth_1h",
        "source": "Binance Vision USD-M daily bookDepth",
        "days_requested": len(dates),
        "start_date": dates[0].strftime("%Y-%m-%d") if dates else None,
        "end_date": dates[-1].strftime("%Y-%m-%d") if dates else None,
        "fetched_days": fetched,
        "skipped_days": skipped,
        "missing_day_count": len(missing_days),
        "missing_days": sorted(missing_days)[:30],
        "error_count": len(errors),
        "errors": errors[:30],
        "workers": max(1, int(workers)),
        "dry_run": bool(dry_run),
        "full": bool(full),
        "output_path": str(output_path),
        "coverage": bookdepth_coverage_report(merged) if not dry_run else {},
        "semantics": {
            "snapshot_type": "cumulative_depth_bands",
            "queue_reconstruction": False,
            "true_absorption_claim": False,
            "live_observable_role": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--days", type=int, default=1275)
    parser.add_argument("--start-date", default="")
    parser.add_argument("--end-date", default="")
    parser.add_argument("--context-dir", default=str(ORDERBOOK_CONTEXT_DIR))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--max-fetch-days", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-report", default="")
    args = parser.parse_args()
    report = update_orderbook_context(
        args.symbol,
        days=args.days,
        start_date=args.start_date or None,
        end_date=args.end_date or None,
        context_dir=args.context_dir,
        dry_run=args.dry_run,
        full=args.full,
        max_fetch_days=args.max_fetch_days if args.max_fetch_days > 0 else None,
        workers=args.workers,
    )
    coverage = report.get("coverage", {})
    print(
        f"BOOKDEPTH_1H | {report['symbol']} | fetched={report['fetched_days']} | "
        f"skipped={report['skipped_days']} | missing={report['missing_day_count']} | "
        f"errors={report['error_count']} | rows={coverage.get('rows', 0)}"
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
