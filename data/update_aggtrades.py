# -*- coding: utf-8 -*-
"""Download Binance Data Vision aggTrades and aggregate them to 1h bars."""

from __future__ import annotations

import argparse
from http.client import IncompleteRead
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib import error as urllib_error
from urllib import request as urllib_request

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.microstructure import (  # noqa: E402
    MICROSTRUCTURE_DIR,
    aggregate_aggtrade_zip,
    aggtrade_output_path,
    aggtrade_partition_path,
    atomic_write_parquet,
    coverage_report,
    merge_aggtrade_frames,
    normalize_symbol,
    read_aggtrade_table,
    validate_aggtrade_frame,
)


DATA_VISION_BASES = {
    "futures": "https://data.binance.vision/data/futures/um/daily/aggTrades",
    "spot": "https://data.binance.vision/data/spot/daily/aggTrades",
}
SPOT_MICROSTRUCTURE_DIR = Path("data/microstructure_spot")


def normalize_market(market: str) -> str:
    value = str(market).strip().lower()
    aliases = {"future": "futures", "um": "futures", "usdm": "futures"}
    value = aliases.get(value, value)
    if value not in DATA_VISION_BASES:
        raise ValueError(f"unsupported market={market!r}; expected futures or spot")
    return value


def default_context_dir(market: str) -> Path:
    return MICROSTRUCTURE_DIR if normalize_market(market) == "futures" else SPOT_MICROSTRUCTURE_DIR


def _date_range(days: int, end_date: str | None = None, start_date: str | None = None) -> list[pd.Timestamp]:
    if end_date:
        end = pd.Timestamp(end_date).normalize()
    else:
        end = pd.Timestamp(datetime.now(timezone.utc)).normalize() - pd.Timedelta(days=1)
    if start_date:
        start = pd.Timestamp(start_date).normalize()
    else:
        start = end - pd.Timedelta(days=int(days) - 1)
    return list(pd.date_range(start, end, freq="D"))


def data_vision_aggtrade_url(symbol: str, date: str | pd.Timestamp, *, market: str = "futures") -> str:
    symbol_key = normalize_symbol(symbol)
    day = pd.Timestamp(date).strftime("%Y-%m-%d")
    market_key = normalize_market(market)
    return f"{DATA_VISION_BASES[market_key]}/{symbol_key}/{symbol_key}-aggTrades-{day}.zip"


def fetch_zip(url: str, *, retries: int = 3, sleep_s: float = 1.0) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(int(retries) + 1):
        try:
            req = urllib_request.Request(url, headers={"User-Agent": "TradeBOTU-aggtrade-updater/1.0"})
            with urllib_request.urlopen(req, timeout=60) as response:
                return response.read()
        except (
            urllib_error.HTTPError,
            urllib_error.URLError,
            TimeoutError,
            IncompleteRead,
            ConnectionResetError,
        ) as exc:
            last_exc = exc
            if isinstance(exc, urllib_error.HTTPError) and exc.code == 404:
                raise
            if attempt >= retries:
                raise
            time.sleep(float(sleep_s) * (2**attempt))
    if last_exc:
        raise last_exc
    raise RuntimeError("aggTrades fetch failed without exception")


def build_from_partitions(
    symbol: str,
    dates: list[pd.Timestamp] | None = None,
    *,
    context_dir: str | Path = MICROSTRUCTURE_DIR,
    timeframe: str = "1h",
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if dates is None:
        symbol_key = normalize_symbol(symbol)
        partition_root = (
            Path(context_dir) / f"daily_aggtrades_{timeframe}" / symbol_key
        )
        paths = sorted(partition_root.glob("*.parquet"))
    else:
        paths = [
            aggtrade_partition_path(
                symbol,
                date,
                timeframe=timeframe,
                context_dir=context_dir,
            )
            for date in dates
        ]
    for path in paths:
        if path.exists():
            frames.append(read_aggtrade_table(path, symbol=symbol))
    return merge_aggtrade_frames(frames, symbol=symbol)


def _fetch_partition(
    symbol_key: str,
    date: pd.Timestamp,
    path: Path,
    *,
    market: str,
    timeframe: str,
    sleep_s: float,
) -> tuple[str, str, str | None]:
    day = date.strftime("%Y-%m-%d")
    url = data_vision_aggtrade_url(symbol_key, date, market=market)
    try:
        data = fetch_zip(url)
        aggregate = aggregate_aggtrade_zip(data, symbol=symbol_key, timeframe=timeframe)
        validation_errors = validate_aggtrade_frame(aggregate)
        if validation_errors:
            return day, "error", str(validation_errors)
        atomic_write_parquet(aggregate, path)
        if sleep_s:
            time.sleep(float(sleep_s))
        return day, "fetched", None
    except urllib_error.HTTPError as exc:
        if exc.code == 404:
            return day, "missing", None
        return day, "error", f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001 - resumable job reports each failed partition
        return day, "error", f"{type(exc).__name__}: {exc}"


def update_aggtrades(
    symbol: str = "SOL",
    *,
    market: str = "futures",
    days: int = 900,
    start_date: str | None = None,
    end_date: str | None = None,
    context_dir: str | Path | None = None,
    dry_run: bool = False,
    full: bool = False,
    max_fetch_days: int | None = None,
    sleep_s: float = 0.05,
    workers: int = 1,
    timeframe: str = "1h",
) -> dict[str, object]:
    market_key = normalize_market(market)
    symbol_key = normalize_symbol(symbol)
    timeframe_key = str(timeframe).strip().lower()
    if timeframe_key not in {"1h", "5m"}:
        raise ValueError("timeframe must be '1h' or '5m'")
    context_root = Path(context_dir) if context_dir is not None else default_context_dir(market_key)
    dates = _date_range(days, end_date=end_date, start_date=start_date)
    partition_paths = [
        aggtrade_partition_path(
            symbol_key,
            date,
            timeframe=timeframe_key,
            context_dir=context_root,
        )
        for date in dates
    ]
    existing_partitions = [path for path in partition_paths if path.exists()]
    fetched_days = 0
    skipped_days = 0
    missing_days: list[str] = []
    errors: list[str] = []

    fetch_jobs: list[tuple[pd.Timestamp, Path]] = []
    for date, path in zip(dates, partition_paths):
        day = date.strftime("%Y-%m-%d")
        if path.exists() and not full:
            skipped_days += 1
            continue
        if max_fetch_days is not None and len(fetch_jobs) >= int(max_fetch_days):
            skipped_days += 1
            continue
        if dry_run:
            fetched_days += 1
            continue
        fetch_jobs.append((date, path))

    if fetch_jobs:
        max_workers = max(1, int(workers))
        if max_workers == 1:
            results = [
                _fetch_partition(
                    symbol_key,
                    date,
                    path,
                    market=market_key,
                    timeframe=timeframe_key,
                    sleep_s=sleep_s,
                )
                for date, path in fetch_jobs
            ]
        else:
            results = []
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(
                        _fetch_partition,
                        symbol_key,
                        date,
                        path,
                        market=market_key,
                        timeframe=timeframe_key,
                        sleep_s=sleep_s,
                    )
                    for date, path in fetch_jobs
                ]
                for future in as_completed(futures):
                    results.append(future.result())
        for day, status, detail in results:
            if status == "fetched":
                fetched_days += 1
            elif status == "missing":
                missing_days.append(day)
            else:
                errors.append(f"{day}: {detail}")

    merged = pd.DataFrame()
    output_path = aggtrade_output_path(
        symbol_key,
        timeframe=timeframe_key,
        context_dir=context_root,
    )
    if not dry_run:
        # Daily partitions may lag the consolidated canonical file (for
        # example, after a server-flow tail was merged into that file). Keep
        # that verified canonical history in the union instead of silently
        # truncating it back to the last locally partitioned day.
        partitioned = build_from_partitions(
            symbol_key,
            None,
            context_dir=context_root,
            timeframe=timeframe_key,
        )
        canonical = read_aggtrade_table(output_path, symbol=symbol_key) if output_path.exists() else pd.DataFrame()
        merged = merge_aggtrade_frames([canonical, partitioned], symbol=symbol_key)
        validation_errors = validate_aggtrade_frame(merged)
        if validation_errors:
            errors.extend([f"merged: {item}" for item in validation_errors])
        elif not merged.empty:
            atomic_write_parquet(merged, output_path)

    return {
        "symbol": symbol_key,
        "market": market_key,
        "context": f"{market_key}_aggtrades_{timeframe_key}",
        "timeframe": timeframe_key,
        "days_requested": len(dates),
        "start_date": dates[0].strftime("%Y-%m-%d") if dates else None,
        "end_date": dates[-1].strftime("%Y-%m-%d") if dates else None,
        "existing_partitions_before": len(existing_partitions),
        "skipped_days": skipped_days,
        "fetched_days": fetched_days,
        "missing_days": missing_days[:20],
        "missing_day_count": len(missing_days),
        "errors": errors[:20],
        "error_count": len(errors),
        "dry_run": bool(dry_run),
        "full": bool(full),
        "max_fetch_days": int(max_fetch_days) if max_fetch_days is not None else None,
        "workers": max(1, int(workers)),
        "output_path": str(output_path),
        "coverage": coverage_report(merged) if not dry_run else {},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--market", choices=("futures", "spot"), default="futures")
    parser.add_argument("--days", type=int, default=900)
    parser.add_argument("--start-date", default="")
    parser.add_argument("--end-date", default="")
    parser.add_argument("--context-dir", default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--max-fetch-days", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeframe", choices=("1h", "5m"), default="1h")
    parser.add_argument("--save-report", default="")
    args = parser.parse_args()

    report = update_aggtrades(
        args.symbol,
        market=args.market,
        days=args.days,
        start_date=args.start_date or None,
        end_date=args.end_date or None,
        context_dir=args.context_dir or None,
        dry_run=args.dry_run,
        full=args.full,
        max_fetch_days=args.max_fetch_days if args.max_fetch_days > 0 else None,
        sleep_s=args.sleep,
        workers=args.workers,
        timeframe=args.timeframe,
    )
    print(
        f"AGGTRADES_{report['timeframe']} | {report['market']} | {report['symbol']} | days={report['days_requested']} | "
        f"fetched={report['fetched_days']} | skipped={report['skipped_days']} | "
        f"errors={report['error_count']} | rows={report.get('coverage', {}).get('rows', 0)}"
    )
    if args.save_report:
        path = Path(args.save_report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        print(f"Saved report: {path}")


if __name__ == "__main__":
    main()
