# -*- coding: utf-8 -*-
"""Backfill canonical USD-M futures OHLCV from Binance Vision monthly archives.

The normal REST updater is intentionally incremental.  This companion command
is for expanding research history to each symbol's available listing history
without replacing current, already-validated candles.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
from typing import Any
from urllib import error as urllib_error
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.binance_vision import fetch_zip_bytes
from data.historical_schema import OUTPUT_COLUMNS, normalize_frame
from data.update_historical import (
    _atomic_write_parquet,
    _fetch_raw_klines,
    _raw_to_frame,
    _validate_frame,
)


BASE_URL = "https://data.binance.vision/data/futures/um/monthly/klines"
SUPPORTED_SYMBOLS = ("BTC", "ETH", "SOL")
KLINE_COLUMNS = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "num_trades",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
)


def _json_safe(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def monthly_archive_url(symbol: str, month: pd.Period, timeframe: str = "1h") -> str:
    symbol_key = symbol.upper().replace("/USDT", "").replace("USDT", "")
    pair = f"{symbol_key}USDT"
    name = f"{pair}-{timeframe}-{month}.zip"
    return f"{BASE_URL}/{pair}/{timeframe}/{name}"


def _parse_archive(payload: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError("archive does not contain a CSV file")
        with archive.open(csv_names[0]) as handle:
            raw = pd.read_csv(handle, header=None)

    if raw.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    if str(raw.iloc[0, 0]).lower() in {"open_time", "open time", "timestamp"}:
        raw = raw.iloc[1:].reset_index(drop=True)
    if raw.shape[1] < len(KLINE_COLUMNS):
        raise ValueError(f"archive has {raw.shape[1]} columns; expected {len(KLINE_COLUMNS)}")

    raw = raw.iloc[:, : len(KLINE_COLUMNS)].copy()
    raw.columns = KLINE_COLUMNS
    raw["timestamp"] = pd.to_datetime(
        pd.to_numeric(raw["timestamp"], errors="coerce"),
        unit="ms",
        utc=True,
    ).dt.tz_localize(None)
    for column in KLINE_COLUMNS[1:]:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    return normalize_frame(
        raw[
            [
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "quote_volume",
                "num_trades",
                "taker_buy_volume",
                "taker_buy_quote_volume",
            ]
        ]
    )


def _load_existing(symbol: str, timeframe: str) -> tuple[Path, pd.DataFrame]:
    path = ROOT / "data" / "historical" / f"{symbol.upper()}USDT_{timeframe}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"canonical historical file not found: {path}")
    return path, normalize_frame(pd.read_parquet(path))


def _months(start: str, end: str) -> list[pd.Period]:
    start_month = pd.Timestamp(start).to_period("M")
    end_month = pd.Timestamp(end).to_period("M")
    if start_month > end_month:
        raise ValueError("start must not be after end")
    return list(pd.period_range(start_month, end_month, freq="M"))


def _gap_preview(frame: pd.DataFrame, timeframe: str = "1h", limit: int = 10) -> list[dict[str, Any]]:
    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
    expected = pd.Timedelta(timeframe)
    gaps = timestamps.diff()
    rows = frame.loc[gaps.ne(expected) & gaps.notna(), ["timestamp"]].head(limit)
    return [
        {
            "previous_timestamp": timestamps.loc[index - 1] if index > 0 else None,
            "next_timestamp": row["timestamp"],
            "gap_hours": float((row["timestamp"] - timestamps.loc[index - 1]) / pd.Timedelta(hours=1))
            if index > 0
            else None,
        }
        for index, row in rows.iterrows()
    ]


def _repair_hourly_gaps(frame: pd.DataFrame, symbol: str, timeframe: str = "1h") -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Fill small archive holes from Binance REST and record every repaired range."""

    expected = pd.Timedelta(timeframe)
    timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
    gaps = timestamps.diff()
    repaired: list[dict[str, Any]] = []
    pieces: list[pd.DataFrame] = [frame]
    for index in frame.index[gaps.ne(expected) & gaps.notna()]:
        previous = timestamps.loc[index - 1]
        following = timestamps.loc[index]
        start = previous + expected
        end = following - expected
        hours = int((end - start) / pd.Timedelta(hours=1)) + 1
        if hours <= 0 or hours > 24 * 7:
            raise ValueError(f"refusing to REST-repair {hours} hours: {start} -> {end}")
        raw = _fetch_raw_klines(
            None,
            f"{symbol.upper()}USDT",
            timeframe,
            int(pd.Timestamp(start, tz="UTC").timestamp() * 1000),
            int(pd.Timestamp(end, tz="UTC").timestamp() * 1000),
        )
        repair = _raw_to_frame(raw)
        expected_rows = hours
        if len(repair) != expected_rows:
            raise ValueError(
                f"REST repair incomplete for {start} -> {end}: expected {expected_rows}, got {len(repair)}"
            )
        pieces.append(repair)
        repaired.append(
            {
                "source": "binance_futures_rest_gap_repair",
                "start": start,
                "end": end,
                "rows": int(len(repair)),
            }
        )
    return normalize_frame(pd.concat(pieces, ignore_index=True)), repaired


def backfill_symbol(
    symbol: str,
    *,
    start: str,
    end: str,
    timeframe: str = "1h",
    dry_run: bool = False,
    repair_gaps: bool = False,
) -> dict[str, Any]:
    symbol_key = symbol.upper()
    if symbol_key not in SUPPORTED_SYMBOLS:
        raise ValueError(f"unsupported symbol {symbol!r}; expected one of {SUPPORTED_SYMBOLS}")
    if timeframe != "1h":
        raise ValueError("only 1h archives are supported by this research backfill")

    path, existing = _load_existing(symbol_key, timeframe)
    frames: list[pd.DataFrame] = []
    missing_months: list[str] = []
    errors: list[str] = []
    for month in _months(start, end):
        try:
            frame = _parse_archive(fetch_zip_bytes(monthly_archive_url(symbol_key, month, timeframe)))
        except urllib_error.HTTPError as exc:
            if exc.code == 404:
                missing_months.append(str(month))
                continue
            errors.append(f"{month}: HTTP {exc.code}")
            continue
        except Exception as exc:  # pragma: no cover - runtime network/archive handling
            errors.append(f"{month}: {type(exc).__name__}: {exc}")
            continue
        if frame.empty:
            errors.append(f"{month}: empty archive")
            continue
        frames.append(frame)

    if errors:
        return {
            "symbol": symbol_key,
            "status": "FAIL",
            "reason": "ARCHIVE_FETCH_OR_PARSE_FAILED",
            "path": path,
            "errors": errors,
            "missing_months": missing_months,
            "written": False,
        }
    if not frames:
        return {
            "symbol": symbol_key,
            "status": "FAIL",
            "reason": "NO_ARCHIVES_FOUND",
            "path": path,
            "errors": [],
            "missing_months": missing_months,
            "written": False,
        }

    archive = pd.concat(frames, ignore_index=True)
    # Existing REST candles win for overlapping months, including the latest
    # current data that is refreshed separately by update_historical.py.
    merged = normalize_frame(pd.concat([archive, existing], ignore_index=True))
    repaired_gaps: list[dict[str, Any]] = []
    validation_errors = _validate_frame(merged, timeframe)
    only_continuity_failures = bool(validation_errors) and all(
        error.startswith("timestamp continuity") for error in validation_errors
    )
    if repair_gaps and only_continuity_failures:
        try:
            merged, repaired_gaps = _repair_hourly_gaps(merged, symbol_key, timeframe)
        except Exception as exc:  # pragma: no cover - runtime network handling
            return {
                "symbol": symbol_key,
                "status": "FAIL",
                "reason": "GAP_REPAIR_FAILED",
                "path": path,
                "errors": [f"{type(exc).__name__}: {exc}"],
                "missing_months": missing_months,
                "written": False,
            }
        validation_errors = _validate_frame(merged, timeframe)
    if validation_errors:
        return {
            "symbol": symbol_key,
            "status": "FAIL",
            "reason": "MERGED_DATA_VALIDATION_FAILED",
            "path": path,
            "errors": validation_errors,
            "gap_preview": _gap_preview(merged, timeframe),
            "missing_months": missing_months,
            "repaired_gaps": repaired_gaps,
            "written": False,
        }

    added_rows = max(0, len(merged) - len(existing))
    if not dry_run:
        _atomic_write_parquet(merged, path)
    return {
        "symbol": symbol_key,
        "status": "PASS",
        "path": path,
        "archive_months_loaded": len(frames),
        "missing_months": missing_months,
        "repaired_gaps": repaired_gaps,
        "archive_rows": int(len(archive)),
        "existing_rows": int(len(existing)),
        "merged_rows": int(len(merged)),
        "added_rows": int(added_rows),
        "start": merged["timestamp"].min(),
        "end": merged["timestamp"].max(),
        "errors": [],
        "written": not dry_run,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill 1h USD-M futures data from Binance Vision monthly archives")
    parser.add_argument("--symbols", nargs="+", default=list(SUPPORTED_SYMBOLS))
    parser.add_argument("--start", default="2019-09-01")
    parser.add_argument("--end", default="2023-11-30")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--repair-gaps", action="store_true", help="repair archive holes of at most seven days from Binance REST")
    parser.add_argument("--save", default="analysis/reports/binance_vision_futures_backfill_report.json")
    args = parser.parse_args()

    rows = [
        backfill_symbol(
            symbol,
            start=args.start,
            end=args.end,
            timeframe=args.timeframe,
            dry_run=args.dry_run,
            repair_gaps=args.repair_gaps,
        )
        for symbol in args.symbols
    ]
    report = {
        "schema_version": "binance_vision_futures_backfill_v1",
        "dataset": "binance_usdm_futures_monthly_klines",
        "timeframe": args.timeframe,
        "start_requested": args.start,
        "end_requested": args.end,
        "dry_run": bool(args.dry_run),
        "rows": rows,
        "status": "PASS" if all(row["status"] == "PASS" for row in rows) else "FAIL",
    }
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    for row in rows:
        print(
            f"{row['symbol']} | {row['status']} | added={row.get('added_rows', 0)} "
            f"| range={row.get('start')} -> {row.get('end')}"
        )
    print(f"Saved: {save_path}")
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
