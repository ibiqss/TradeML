"""Proprietary Data Goldmine Quality & Readiness Auditor (stdlib only).

Audits the three live-collected server data streams so research and operations
can verify coverage, data quality, disk growth, and OOS readiness directly on the
Ubuntu host (`/usr/bin/python3`, zero external dependencies) or locally:

1. Cross-exchange crowd ratios (`tools/xex_crowd_recorder.py`, `*.jsonl`)
2. Deribit BTC/ETH option quotes (`tools/deribit_quote_recorder.py`, `*.jsonl`)
3. Binance USD-M liquidation archive (`data/liquidation_collector.py`,
   `liquidation_collector_heartbeat.json`, `.parquet` / `.jsonl` / `.jsonl.gz` /
   `.csv.gz`)

Usage:
    python3 tools/data_goldmine_audit.py \\
        --xex-dir /var/lib/tradebot/xex_crowd \\
        --deribit-dir /var/lib/tradebot/deribit_quotes \\
        --liq-dir /opt/tradebot/current/data/stream_archive \\
        --out-json analysis/reports/data_goldmine_audit.json \\
        --out-md analysis/reports/data_goldmine_audit.md
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import shutil
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = "data_goldmine_audit_v1"

XEX_OOS_MIN_DAYS = 180
XEX_OOS_MIN_COVERAGE_PCT = 85.0
XEX_PILOT_MIN_DAYS = 60

DERIBIT_OOS_MIN_FRIDAYS = 26
DERIBIT_PILOT_MIN_FRIDAYS = 8

LIQ_OOS_MIN_DAYS = 180
LIQ_OOS_MIN_COVERAGE_PCT = 85.0
LIQ_PILOT_MIN_DAYS = 60

DEFAULT_DRIVE_GB = 45.0
DEFAULT_TARGET_DISK_PCT = 80.0
OPT_TRADEBOT_BASELINE_GB = 20.0
HEARTBEAT_MAX_AGE_SECONDS = 1800.0  # matches tools/ops_health.py (0.5h)

_DATE_DASH_RE = re.compile(r"(20\d{2})-(\d{2})-(\d{2})")
_DATE_COMPACT_RE = re.compile(r"(?:^|[^0-9])(20\d{2})(\d{2})(\d{2})(?:[^0-9]|$)")
_SYMBOL_IN_NAME_RE = re.compile(r"(?:^|[_\-/])([A-Z0-9]{2,15}USD(?:T|C)?)(?:[_\-.]|$)")
_LIQ_ARCHIVE_SUFFIXES = (".parquet", ".jsonl", ".jsonl.gz", ".csv.gz", ".json")
_STREAM_BUCKET_NAMES = {"forceOrder", "aggTrade", "flow", "depth", "candles"}


def _resolve_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _parse_ts(value: Any) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        if not math.isfinite(num):
            return None
        seconds = num / 1000.0 if abs(num) >= 1e11 else num
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        try:
            num = float(text)
        except ValueError:
            return None
        seconds = num / 1000.0 if abs(num) >= 1e11 else num
        try:
            return datetime.fromtimestamp(seconds, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _extract_date_from_name(name: str) -> date | None:
    match = _DATE_DASH_RE.search(name)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            pass
    match = _DATE_COMPACT_RE.search(name)
    if match:
        try:
            return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            pass
    return None


def _is_temp_or_hidden(path: Path) -> bool:
    return path.name.startswith(".") or ".tmp-" in path.name


def _iter_json_records(path: Path) -> Iterable[tuple[bool, dict[str, Any] | None]]:
    lower_name = path.name.lower()
    is_gz = lower_name.endswith(".gz")
    is_single_json = lower_name.endswith(".json")
    opener = gzip.open if is_gz else open
    try:
        with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
            if is_single_json:
                raw = handle.read()
                stripped = raw.strip()
                if not stripped:
                    return
                try:
                    decoded = json.loads(stripped)
                except ValueError:
                    for line in raw.splitlines():
                        line_str = line.strip()
                        if not line_str:
                            continue
                        try:
                            item = json.loads(line_str)
                        except ValueError:
                            yield False, None
                            continue
                        if isinstance(item, dict):
                            yield True, item
                        else:
                            yield False, None
                    return
                if isinstance(decoded, dict):
                    yield True, decoded
                elif isinstance(decoded, list):
                    for item in decoded:
                        if isinstance(item, dict):
                            yield True, item
                        else:
                            yield False, None
                else:
                    yield False, None
                return

            for line in handle:
                line_str = line.strip()
                if not line_str:
                    continue
                try:
                    item = json.loads(line_str)
                except ValueError:
                    yield False, None
                    continue
                if isinstance(item, dict):
                    yield True, item
                else:
                    yield False, None
    except (OSError, EOFError, gzip.BadGzipFile):
        yield False, None


def _compute_hour_stats(hours: set[datetime]) -> dict[str, Any]:
    if not hours:
        return {
            "expected_hours": 0,
            "observed_hours": 0,
            "hourly_gap_count": 0,
            "contiguous_gap_events": 0,
            "longest_gap_hours": 0,
            "hourly_coverage_pct": 0.0,
        }
    ordered = sorted(hours)
    first_hour = ordered[0]
    last_hour = ordered[-1]
    expected_hours = int((last_hour - first_hour).total_seconds() // 3600) + 1
    observed_hours = len(ordered)
    hourly_gap_count = max(0, expected_hours - observed_hours)
    contiguous_gap_events = 0
    longest_gap_hours = 0
    for prev_h, curr_h in zip(ordered, ordered[1:]):
        missing = int((curr_h - prev_h).total_seconds() // 3600) - 1
        if missing > 0:
            contiguous_gap_events += 1
            if missing > longest_gap_hours:
                longest_gap_hours = missing
    coverage_pct = round((observed_hours / expected_hours) * 100.0, 2) if expected_hours > 0 else 0.0
    return {
        "expected_hours": expected_hours,
        "observed_hours": observed_hours,
        "hourly_gap_count": hourly_gap_count,
        "contiguous_gap_events": contiguous_gap_events,
        "longest_gap_hours": longest_gap_hours,
        "hourly_coverage_pct": coverage_pct,
    }


def _estimate_target_dates(
    last_date: date | None,
    observed_days: int,
    calendar_span_days: int,
    target_days: int,
) -> tuple[int, str | None, str | None]:
    remaining = max(0, target_days - observed_days)
    if last_date is None or remaining == 0:
        return remaining, None, None
    est_continuous = (last_date + timedelta(days=remaining)).isoformat()
    est_observed_rate: str | None = None
    if observed_days > 0 and calendar_span_days > 0:
        rate = observed_days / calendar_span_days
        projected_calendar_days = math.ceil(remaining / rate)
        est_observed_rate = (last_date + timedelta(days=projected_calendar_days)).isoformat()
    return remaining, est_continuous, est_observed_rate


def _is_xex_body_api_error(body: Any) -> bool:
    parsed: Any = body
    if isinstance(body, str):
        stripped = body.strip()
        if not stripped:
            return True
        if stripped[0] not in "{[":
            return False
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return False
    if isinstance(parsed, dict):
        if parsed.get("error"):
            return True
        if "retCode" in parsed and parsed["retCode"] not in (0, "0"):
            return True
        if "code" in parsed and str(parsed["code"]) not in ("0", "00000", "200"):
            return True
        body_status = parsed.get("status")
        if isinstance(body_status, str) and body_status.strip().lower() in {
            "error",
            "fail",
            "failed",
        }:
            return True
    return False


def _is_xex_body_empty_payload(body: Any) -> bool:
    parsed: Any = body
    if isinstance(body, str):
        stripped = body.strip()
        if not stripped or stripped[0] not in "{[":
            return False
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return False
    if isinstance(parsed, list):
        return len(parsed) == 0
    if isinstance(parsed, dict):
        if "data" in parsed:
            data = parsed["data"]
            if data is None or data == []:
                return True
            if isinstance(data, dict) and data.get("list") == []:
                return True
        if "result" in parsed and isinstance(parsed["result"], dict):
            if parsed["result"].get("list") == []:
                return True
    return False


def audit_xex_crowd(xex_dir: str | Path, *, now: datetime | None = None) -> dict[str, Any]:
    """Audit hourly cross-exchange crowd ratio JSONL/JSON recordings."""
    _ = _resolve_now(now)
    root = Path(xex_dir)
    if not root.exists() or not root.is_dir():
        return {
            "stream": "xex_crowd",
            "directory": str(root),
            "exists": False,
            "total_files": 0,
            "total_size_bytes": 0,
            "total_size_mb": 0.0,
            "first_ts": None,
            "last_ts": None,
            "date_range": None,
            "unique_days": 0,
            "calendar_span_days": 0,
            "unique_exchanges": [],
            "unique_symbols": [],
            "unique_endpoints": [],
            "total_records": 0,
            "valid_records": 0,
            "parse_errors": 0,
            "error_null_count": 0,
            "empty_payload_count": 0,
            "error_null_ratio": 0.0,
            "expected_hours": 0,
            "observed_hours": 0,
            "hourly_gap_count": 0,
            "contiguous_gap_events": 0,
            "longest_gap_hours": 0,
            "hourly_coverage_pct": 0.0,
            "daily_coverage_pct": 0.0,
            "readiness_status": "MISSING",
            "days_remaining_to_180": XEX_OOS_MIN_DAYS,
            "estimated_180d_date": None,
            "estimated_180d_date_at_observed_rate": None,
            "readiness_note": "Directory does not exist.",
        }

    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and not _is_temp_or_hidden(p)
        and p.suffix.lower() in {".jsonl", ".json"}
    )
    total_bytes = sum(p.stat().st_size for p in files)
    exchanges: set[str] = set()
    symbols: set[str] = set()
    endpoints: set[str] = set()
    observed_hours: set[datetime] = set()
    observed_dates: set[date] = set()
    first_ts: datetime | None = None
    last_ts: datetime | None = None
    total_records = 0
    parse_errors = 0
    error_null_count = 0
    empty_payload_count = 0

    for path in files:
        for is_valid, rec in _iter_json_records(path):
            total_records += 1
            if not is_valid or rec is None:
                parse_errors += 1
                error_null_count += 1
                continue

            ts = None
            for key in ("fetched_at", "timestamp", "ts", "time"):
                if key in rec:
                    ts = _parse_ts(rec.get(key))
                    if ts is not None:
                        break
            if ts is not None:
                if first_ts is None or ts < first_ts:
                    first_ts = ts
                if last_ts is None or ts > last_ts:
                    last_ts = ts
                observed_hours.add(ts.replace(minute=0, second=0, microsecond=0))
                observed_dates.add(ts.date())

            exchange = rec.get("exchange")
            if isinstance(exchange, str) and exchange.strip():
                exchanges.add(exchange.strip())
            symbol = rec.get("symbol")
            if isinstance(symbol, str) and symbol.strip():
                symbols.add(symbol.strip().upper())
            name = rec.get("name")
            if isinstance(name, str) and name.strip():
                endpoints.add(name.strip())

            status = rec.get("status")
            body = rec.get("body")
            is_error = False
            if rec.get("ok") is False:
                is_error = True
            elif status is not None and status != 200:
                is_error = True
            elif body is None or (isinstance(body, str) and not body.strip()):
                is_error = True
            elif _is_xex_body_api_error(body):
                is_error = True

            if is_error:
                error_null_count += 1
            elif _is_xex_body_empty_payload(body):
                empty_payload_count += 1

    hour_stats = _compute_hour_stats(observed_hours)
    unique_days = len(observed_dates)
    if observed_dates:
        first_date = min(observed_dates)
        last_date = max(observed_dates)
        calendar_span_days = (last_date - first_date).days + 1
        daily_coverage_pct = round((unique_days / calendar_span_days) * 100.0, 2)
    else:
        last_date = None
        calendar_span_days = 0
        daily_coverage_pct = 0.0

    hourly_cov = hour_stats["hourly_coverage_pct"]
    if unique_days >= XEX_OOS_MIN_DAYS and hourly_cov >= XEX_OOS_MIN_COVERAGE_PCT:
        readiness = "READY_FOR_OOS"
        note = "Meets >= 180 unique UTC days and >= 85% hourly coverage."
    elif unique_days >= XEX_PILOT_MIN_DAYS:
        readiness = "PILOT_READY"
        if unique_days >= XEX_OOS_MIN_DAYS:
            note = (
                f"Has {unique_days} days but hourly coverage {hourly_cov:.2f}% "
                f"is below {XEX_OOS_MIN_COVERAGE_PCT:.0f}% required for READY_FOR_OOS."
            )
        else:
            note = f"Meets >= {XEX_PILOT_MIN_DAYS} days pilot threshold; collecting toward {XEX_OOS_MIN_DAYS} days."
    else:
        readiness = "COLLECTING"
        note = f"Collecting toward {XEX_PILOT_MIN_DAYS}d pilot / {XEX_OOS_MIN_DAYS}d OOS thresholds."

    remaining_days, est_date, est_rate_date = _estimate_target_dates(
        last_date, unique_days, calendar_span_days, XEX_OOS_MIN_DAYS
    )
    error_ratio = round(error_null_count / total_records, 6) if total_records > 0 else 0.0

    return {
        "stream": "xex_crowd",
        "directory": str(root),
        "exists": True,
        "total_files": len(files),
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024.0 * 1024.0), 4),
        "first_ts": first_ts.isoformat() if first_ts else None,
        "last_ts": last_ts.isoformat() if last_ts else None,
        "date_range": f"{first_ts.isoformat()} -> {last_ts.isoformat()}" if first_ts and last_ts else None,
        "unique_days": unique_days,
        "calendar_span_days": calendar_span_days,
        "unique_exchanges": sorted(exchanges),
        "unique_symbols": sorted(symbols),
        "unique_endpoints": sorted(endpoints),
        "total_records": total_records,
        "valid_records": total_records - error_null_count,
        "parse_errors": parse_errors,
        "error_null_count": error_null_count,
        "empty_payload_count": empty_payload_count,
        "error_null_ratio": error_ratio,
        **hour_stats,
        "daily_coverage_pct": daily_coverage_pct,
        "readiness_status": readiness,
        "days_remaining_to_180": remaining_days,
        "estimated_180d_date": est_date,
        "estimated_180d_date_at_observed_rate": est_rate_date,
        "readiness_note": note,
    }


def _count_fridays_inclusive(start_date: date, end_date: date) -> int:
    if end_date < start_date:
        return 0
    offset = (4 - start_date.weekday()) % 7
    first_friday = start_date + timedelta(days=offset)
    if first_friday > end_date:
        return 0
    return ((end_date - first_friday).days // 7) + 1


def audit_deribit_quotes(deribit_dir: str | Path, *, now: datetime | None = None) -> dict[str, Any]:
    """Audit hourly Deribit BTC/ETH option quote JSONL files."""
    _ = _resolve_now(now)
    root = Path(deribit_dir)
    if not root.exists() or not root.is_dir():
        return {
            "stream": "deribit_quotes",
            "directory": str(root),
            "exists": False,
            "total_files": 0,
            "total_size_bytes": 0,
            "total_size_mb": 0.0,
            "first_ts": None,
            "last_ts": None,
            "date_range": None,
            "unique_days": 0,
            "calendar_span_days": 0,
            "unique_friday_10_utc_snapshots": 0,
            "clean_friday_10_utc_snapshots": 0,
            "expected_fridays_in_span": 0,
            "friday_10_utc_coverage_pct": 0.0,
            "friday_10_utc_dates": [],
            "clean_friday_10_utc_dates": [],
            "unique_currencies": [],
            "expected_hours": 0,
            "observed_hours": 0,
            "hourly_gap_count": 0,
            "contiguous_gap_events": 0,
            "longest_gap_hours": 0,
            "hourly_coverage_pct": 0.0,
            "total_snapshots": 0,
            "failed_snapshots": 0,
            "empty_snapshots": 0,
            "total_quote_rows": 0,
            "null_quote_rows": 0,
            "null_empty_quote_rate": 0.0,
            "quote_row_null_rate": 0.0,
            "snapshot_error_empty_rate": 0.0,
            "parse_errors": 0,
            "readiness_status": "MISSING",
            "fridays_remaining_to_26": DERIBIT_OOS_MIN_FRIDAYS,
            "estimated_ready_date": None,
            "readiness_note": "Directory does not exist.",
        }

    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and not _is_temp_or_hidden(p)
        and p.suffix.lower() in {".jsonl", ".json"}
    )
    total_bytes = sum(p.stat().st_size for p in files)
    currencies: set[str] = set()
    observed_hours: set[datetime] = set()
    observed_dates: set[date] = set()
    friday_slots: dict[date, dict[str, bool]] = {}

    first_ts: datetime | None = None
    last_ts: datetime | None = None
    total_snapshots = 0
    failed_snapshots = 0
    empty_snapshots = 0
    parse_errors = 0
    total_quote_rows = 0
    null_quote_rows = 0

    for path in files:
        for is_valid, rec in _iter_json_records(path):
            total_snapshots += 1
            if not is_valid or rec is None:
                parse_errors += 1
                failed_snapshots += 1
                continue

            ts = None
            for key in ("fetched_at", "timestamp", "ts", "time"):
                if key in rec:
                    ts = _parse_ts(rec.get(key))
                    if ts is not None:
                        break
            if ts is not None:
                if first_ts is None or ts < first_ts:
                    first_ts = ts
                if last_ts is None or ts > last_ts:
                    last_ts = ts
                observed_hours.add(ts.replace(minute=0, second=0, microsecond=0))
                observed_dates.add(ts.date())

            currency = rec.get("currency")
            if isinstance(currency, str) and currency.strip():
                currencies.add(currency.strip().upper())

            is_friday_10 = ts is not None and ts.weekday() == 4 and ts.hour == 10
            slot: dict[str, bool] | None = None
            if is_friday_10 and ts is not None:
                slot = friday_slots.setdefault(
                    ts.date(),
                    {"has_valid_quote": False, "has_failure": False, "has_empty": False},
                )

            ok_flag = rec.get("ok")
            status = rec.get("status")
            rows = rec.get("rows")
            if ok_flag is False or (ok_flag is None and status is not None and status != 200):
                failed_snapshots += 1
                if slot is not None:
                    slot["has_failure"] = True
                continue

            if not isinstance(rows, list) or len(rows) == 0:
                empty_snapshots += 1
                if slot is not None:
                    slot["has_empty"] = True
                continue

            snapshot_has_valid_quote = False
            for q in rows:
                if not isinstance(q, dict):
                    null_quote_rows += 1
                    total_quote_rows += 1
                    continue
                total_quote_rows += 1
                inst = q.get("instrument_name")
                if isinstance(inst, str) and "-" in inst:
                    currencies.add(inst.split("-", 1)[0].strip().upper())
                bid = q.get("bid_price")
                ask = q.get("ask_price")
                if _is_finite_number(bid) and _is_finite_number(ask):
                    snapshot_has_valid_quote = True
                else:
                    null_quote_rows += 1

            if slot is not None:
                if snapshot_has_valid_quote:
                    slot["has_valid_quote"] = True
                else:
                    slot["has_empty"] = True

    hour_stats = _compute_hour_stats(observed_hours)
    unique_days = len(observed_dates)
    if observed_dates:
        first_date = min(observed_dates)
        last_date = max(observed_dates)
        calendar_span_days = (last_date - first_date).days + 1
        expected_fridays = _count_fridays_inclusive(first_date, last_date)
    else:
        last_date = None
        calendar_span_days = 0
        expected_fridays = 0

    friday_dates = sorted(friday_slots)
    clean_friday_dates = sorted(
        d
        for d, info in friday_slots.items()
        if info["has_valid_quote"] and not info["has_failure"] and not info["has_empty"]
    )
    unique_fridays = len(friday_dates)
    clean_fridays = len(clean_friday_dates)
    friday_cov_pct = (
        round((clean_fridays / expected_fridays) * 100.0, 2) if expected_fridays > 0 else 0.0
    )

    denom = total_quote_rows + failed_snapshots + empty_snapshots
    null_empty_rate = (
        round((null_quote_rows + failed_snapshots + empty_snapshots) / denom, 6)
        if denom > 0
        else 0.0
    )
    row_null_rate = (
        round(null_quote_rows / total_quote_rows, 6)
        if total_quote_rows > 0
        else (1.0 if total_snapshots > 0 else 0.0)
    )
    snapshot_err_empty_rate = (
        round((failed_snapshots + empty_snapshots) / total_snapshots, 6)
        if total_snapshots > 0
        else 0.0
    )

    if clean_fridays >= DERIBIT_OOS_MIN_FRIDAYS:
        readiness = "READY_FOR_OOS"
        note = f"Meets >= {DERIBIT_OOS_MIN_FRIDAYS} clean Friday 10:00 UTC option-selling snapshots."
    elif clean_fridays >= DERIBIT_PILOT_MIN_FRIDAYS:
        readiness = "PILOT_READY"
        note = (
            f"Meets >= {DERIBIT_PILOT_MIN_FRIDAYS} clean Fridays pilot threshold; "
            f"collecting toward {DERIBIT_OOS_MIN_FRIDAYS} clean Fridays."
        )
    else:
        readiness = "COLLECTING"
        note = (
            f"Collecting toward {DERIBIT_PILOT_MIN_FRIDAYS} pilot / "
            f"{DERIBIT_OOS_MIN_FRIDAYS} OOS clean Friday 10:00 UTC snapshots."
        )

    fridays_remaining = max(0, DERIBIT_OOS_MIN_FRIDAYS - clean_fridays)
    est_ready_date = (
        (last_date + timedelta(weeks=fridays_remaining)).isoformat()
        if last_date is not None and fridays_remaining > 0
        else None
    )

    return {
        "stream": "deribit_quotes",
        "directory": str(root),
        "exists": True,
        "total_files": len(files),
        "total_size_bytes": total_bytes,
        "total_size_mb": round(total_bytes / (1024.0 * 1024.0), 4),
        "first_ts": first_ts.isoformat() if first_ts else None,
        "last_ts": last_ts.isoformat() if last_ts else None,
        "date_range": f"{first_ts.isoformat()} -> {last_ts.isoformat()}" if first_ts and last_ts else None,
        "unique_days": unique_days,
        "calendar_span_days": calendar_span_days,
        "unique_friday_10_utc_snapshots": unique_fridays,
        "clean_friday_10_utc_snapshots": clean_fridays,
        "expected_fridays_in_span": expected_fridays,
        "friday_10_utc_coverage_pct": friday_cov_pct,
        "friday_10_utc_dates": [d.isoformat() for d in friday_dates],
        "clean_friday_10_utc_dates": [d.isoformat() for d in clean_friday_dates],
        "unique_currencies": sorted(currencies),
        **hour_stats,
        "total_snapshots": total_snapshots,
        "failed_snapshots": failed_snapshots,
        "empty_snapshots": empty_snapshots,
        "total_quote_rows": total_quote_rows,
        "null_quote_rows": null_quote_rows,
        "null_empty_quote_rate": null_empty_rate,
        "quote_row_null_rate": row_null_rate,
        "snapshot_error_empty_rate": snapshot_err_empty_rate,
        "parse_errors": parse_errors,
        "readiness_status": readiness,
        "fridays_remaining_to_26": fridays_remaining,
        "estimated_ready_date": est_ready_date,
        "readiness_note": note,
    }


def _find_heartbeat_path(root: Path) -> Path | None:
    direct = root / "liquidation_collector_heartbeat.json"
    if direct.is_file():
        return direct
    if root.name == "forceOrder":
        parent_hb = root.parent / "liquidation_collector_heartbeat.json"
        if parent_hb.is_file():
            return parent_hb
    matches = sorted(
        p
        for p in root.rglob("*heartbeat*.json")
        if p.is_file() and not _is_temp_or_hidden(p)
    )
    return matches[0] if matches else None


def _inspect_heartbeat(root: Path, ref_now: datetime) -> dict[str, Any]:
    hb_path = _find_heartbeat_path(root)
    if hb_path is None:
        return {
            "found": False,
            "path": None,
            "freshness": "MISSING",
            "age_seconds": None,
            "age_minutes": None,
            "status": None,
            "updated_at": None,
            "content": None,
        }
    try:
        raw_text = hb_path.read_text(encoding="utf-8", errors="replace")
        content = json.loads(raw_text)
        if not isinstance(content, dict):
            raise ValueError("heartbeat payload is not a JSON object")
    except (OSError, ValueError):
        return {
            "found": True,
            "path": str(hb_path),
            "freshness": "INVALID",
            "age_seconds": None,
            "age_minutes": None,
            "status": None,
            "updated_at": None,
            "content": None,
        }

    hb_ts = _parse_ts(content.get("updated_at"))
    if hb_ts is None:
        try:
            hb_ts = datetime.fromtimestamp(hb_path.stat().st_mtime, tz=timezone.utc)
        except OSError:
            hb_ts = None

    if hb_ts is None:
        age_seconds = None
        age_minutes = None
        freshness = "INVALID"
    else:
        age_seconds = round(max(0.0, (ref_now - hb_ts).total_seconds()), 2)
        age_minutes = round(age_seconds / 60.0, 2)
        freshness = "FRESH" if age_seconds <= HEARTBEAT_MAX_AGE_SECONDS else "STALE"

    return {
        "found": True,
        "path": str(hb_path),
        "freshness": freshness,
        "age_seconds": age_seconds,
        "age_minutes": age_minutes,
        "status": content.get("status"),
        "updated_at": content.get("updated_at") or (hb_ts.isoformat() if hb_ts else None),
        "content": content,
    }


def _archive_extension(name: str) -> str | None:
    lower = name.lower()
    for ext in _LIQ_ARCHIVE_SUFFIXES:
        if lower.endswith(ext):
            return ext
    return None


def _extract_symbols_from_path(rel_parts: tuple[str, ...], filename: str) -> set[str]:
    found: set[str] = set()
    if rel_parts:
        head = rel_parts[0]
        if head in {"forceOrder", "aggTrade", "depth", "candles"} and len(rel_parts) >= 3:
            candidate = rel_parts[1].upper()
            if candidate.isalnum():
                found.add(candidate)
        if head == "flow" and len(rel_parts) >= 4:
            candidate = rel_parts[2].upper()
            if candidate.isalnum():
                found.add(candidate)
    for match in _SYMBOL_IN_NAME_RE.finditer(filename.upper()):
        found.add(match.group(1))
    return found


def _extract_symbol_from_record(rec: dict[str, Any]) -> str | None:
    payload = rec.get("payload")
    inner = payload if isinstance(payload, dict) else rec
    order = inner.get("o")
    raw = None
    if isinstance(order, dict):
        raw = order.get("s")
    if raw is None:
        raw = inner.get("s") or inner.get("symbol") or rec.get("s") or rec.get("symbol")
    if raw is None:
        return None
    cleaned = str(raw).upper().replace("/", "").replace(":USDT", "").replace("-", "").strip()
    return cleaned or None


def _count_csv_gz_records(path: Path) -> tuple[int, int]:
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            lines = [line for line in handle if line.strip()]
        if not lines:
            return 0, 0
        # Assume a header row when first line contains non-numeric alpha field names.
        has_header = bool(re.search(r"[A-Za-z_]", lines[0]))
        return max(0, len(lines) - (1 if has_header else 0)), 0
    except (OSError, EOFError, gzip.BadGzipFile):
        return 0, 1


def audit_liquidation_archive(
    liq_dir: str | Path,
    *,
    drive_gb: float = DEFAULT_DRIVE_GB,
    target_disk_pct: float = DEFAULT_TARGET_DISK_PCT,
    baseline_used_gb: float = 0.0,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Audit liquidation/stream archive files, heartbeat, coverage, and disk projection."""
    ref_now = _resolve_now(now)
    root = Path(liq_dir)
    target_gb = drive_gb * (target_disk_pct / 100.0)
    target_mb = target_gb * 1024.0

    if not root.exists() or not root.is_dir():
        return {
            "stream": "liquidation_archive",
            "directory": str(root),
            "exists": False,
            "total_files": 0,
            "file_types": {},
            "total_size_bytes": 0,
            "total_size_mb": 0.0,
            "total_size_gb": 0.0,
            "heartbeat": _inspect_heartbeat(root, ref_now),
            "first_date": None,
            "last_date": None,
            "date_range": None,
            "date_span_days": 0,
            "unique_days": 0,
            "daily_file_coverage_pct": 0.0,
            "coverage_scope": "none",
            "total_parsed_records": 0,
            "parse_errors": 0,
            "unique_symbols": [],
            "by_stream": {},
            "disk_growth_mb_per_day": 0.0,
            "recent_7d_mb_per_day": 0.0,
            "drive_capacity_gb": float(drive_gb),
            "disk_target_pct": float(target_disk_pct),
            "disk_target_gb": round(target_gb, 2),
            "projected_days_to_80pct_45gb": None,
            "projected_days_to_80pct_45gb_with_20gb_base": None,
            "host_disk_usage": None,
            "readiness_status": "MISSING",
            "days_remaining_to_180": LIQ_OOS_MIN_DAYS,
            "estimated_180d_date": None,
            "readiness_note": "Directory does not exist.",
        }

    hb_info = _inspect_heartbeat(root, ref_now)
    hb_path_resolved = Path(hb_info["path"]).resolve() if hb_info["path"] else None

    file_records: list[dict[str, Any]] = []
    file_types: dict[str, int] = {}
    symbols: set[str] = set()
    total_parsed_records = 0
    parse_errors = 0

    for path in sorted(root.rglob("*")):
        if not path.is_file() or _is_temp_or_hidden(path):
            continue
        if hb_path_resolved is not None and path.resolve() == hb_path_resolved:
            continue
        if "heartbeat" in path.name.lower() and path.suffix.lower() == ".json":
            continue
        ext = _archive_extension(path.name)
        if ext is None:
            continue

        stat = path.stat()
        size_bytes = int(stat.st_size)
        rel_parts = path.relative_to(root).parts
        stream_bucket = rel_parts[0] if len(rel_parts) > 1 and rel_parts[0] in _STREAM_BUCKET_NAMES else (
            rel_parts[0] if len(rel_parts) > 1 else "root"
        )
        file_date = _extract_date_from_name(path.name)
        date_source = "filename"
        if file_date is None:
            file_date = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).date()
            date_source = "mtime"

        file_types[ext] = file_types.get(ext, 0) + 1
        symbols.update(_extract_symbols_from_path(rel_parts, path.name))

        file_parsed = 0
        file_parse_errors = 0
        if ext in {".jsonl", ".jsonl.gz", ".json"}:
            for is_valid, rec in _iter_json_records(path):
                if is_valid and rec is not None:
                    file_parsed += 1
                    rec_sym = _extract_symbol_from_record(rec)
                    if rec_sym:
                        symbols.add(rec_sym)
                else:
                    file_parse_errors += 1
        elif ext == ".csv.gz":
            file_parsed, file_parse_errors = _count_csv_gz_records(path)
        # Note: `.parquet` is intentionally handled via filename/size/mtime metadata only (no pyarrow).

        total_parsed_records += file_parsed
        parse_errors += file_parse_errors
        file_records.append(
            {
                "path": path,
                "stream": stream_bucket,
                "date": file_date,
                "date_source": date_source,
                "bytes": size_bytes,
                "ext": ext,
                "parsed_records": file_parsed,
                "parse_errors": file_parse_errors,
            }
        )

    total_bytes = sum(item["bytes"] for item in file_records)
    exact_size_mb = total_bytes / (1024.0 * 1024.0)
    total_size_mb = round(exact_size_mb, 4)
    total_size_gb = round(total_bytes / (1024.0 ** 3), 6)

    by_stream: dict[str, dict[str, Any]] = {}
    for item in file_records:
        bucket = by_stream.setdefault(
            item["stream"],
            {"files": 0, "size_bytes": 0, "dates": set(), "parsed_records": 0},
        )
        bucket["files"] += 1
        bucket["size_bytes"] += item["bytes"]
        bucket["dates"].add(item["date"])
        bucket["parsed_records"] += item["parsed_records"]

    by_stream_summary: dict[str, dict[str, Any]] = {}
    for s_name, s_data in sorted(by_stream.items()):
        s_dates = sorted(s_data["dates"])
        s_span = (s_dates[-1] - s_dates[0]).days + 1 if s_dates else 0
        by_stream_summary[s_name] = {
            "files": s_data["files"],
            "size_mb": round(s_data["size_bytes"] / (1024.0 * 1024.0), 4),
            "unique_days": len(s_dates),
            "first_date": s_dates[0].isoformat() if s_dates else None,
            "last_date": s_dates[-1].isoformat() if s_dates else None,
            "daily_coverage_pct": round((len(s_dates) / s_span) * 100.0, 2) if s_span > 0 else 0.0,
            "parsed_records": s_data["parsed_records"],
        }

    # Prefer `forceOrder` stream for liquidation readiness when multiple stream subdirs coexist.
    has_force_order = "forceOrder" in by_stream and by_stream["forceOrder"]["files"] > 0
    if has_force_order and len(by_stream) > 1:
        coverage_items = [item for item in file_records if item["stream"] == "forceOrder"]
        coverage_scope = "forceOrder"
    else:
        coverage_items = file_records
        coverage_scope = "all_files" if file_records else "none"

    cov_dates = sorted({item["date"] for item in coverage_items})
    unique_days = len(cov_dates)
    if cov_dates:
        first_date = cov_dates[0]
        last_date = cov_dates[-1]
        date_span_days = (last_date - first_date).days + 1
        daily_cov_pct = round((unique_days / date_span_days) * 100.0, 2)
    else:
        first_date = None
        last_date = None
        date_span_days = 0
        daily_cov_pct = 0.0

    all_dates = [item["date"] for item in file_records]
    if all_dates:
        all_first = min(all_dates)
        all_last = max(all_dates)
        all_span_days = (all_last - all_first).days + 1
        exact_growth_mb_per_day = exact_size_mb / all_span_days
        growth_mb_per_day = round(exact_growth_mb_per_day, 6)
        recent_cutoff = all_last - timedelta(days=6)
        recent_bytes = sum(item["bytes"] for item in file_records if item["date"] >= recent_cutoff)
        recent_span = min(7, all_span_days)
        recent_7d_mb_per_day = round((recent_bytes / (1024.0 * 1024.0)) / recent_span, 6)
    else:
        exact_growth_mb_per_day = 0.0
        growth_mb_per_day = 0.0
        recent_7d_mb_per_day = 0.0

    if exact_growth_mb_per_day > 0:
        remaining_mb = max(0.0, target_mb - (baseline_used_gb * 1024.0) - exact_size_mb)
        projected_days_80 = round(remaining_mb / exact_growth_mb_per_day, 1)
        remaining_with_20gb_mb = max(
            0.0, target_mb - (OPT_TRADEBOT_BASELINE_GB * 1024.0) - exact_size_mb
        )
        projected_days_20gb_base = round(remaining_with_20gb_mb / exact_growth_mb_per_day, 1)
    else:
        projected_days_80 = None
        projected_days_20gb_base = None

    try:
        du = shutil.disk_usage(root)
        host_disk = {
            "total_gb": round(du.total / (1024.0 ** 3), 2),
            "used_gb": round(du.used / (1024.0 ** 3), 2),
            "free_gb": round(du.free / (1024.0 ** 3), 2),
            "used_pct": round((du.used / du.total) * 100.0, 2) if du.total > 0 else 0.0,
        }
    except OSError:
        host_disk = None

    if unique_days >= LIQ_OOS_MIN_DAYS and daily_cov_pct >= LIQ_OOS_MIN_COVERAGE_PCT:
        readiness = "READY_FOR_OOS"
        note = "Meets >= 180 unique days and >= 85% daily archive coverage."
    elif unique_days >= LIQ_PILOT_MIN_DAYS:
        readiness = "PILOT_READY"
        if unique_days >= LIQ_OOS_MIN_DAYS:
            note = (
                f"Has {unique_days} days but daily coverage {daily_cov_pct:.2f}% "
                f"is below {LIQ_OOS_MIN_COVERAGE_PCT:.0f}% required for READY_FOR_OOS."
            )
        else:
            note = f"Meets >= {LIQ_PILOT_MIN_DAYS} days pilot threshold; collecting toward {LIQ_OOS_MIN_DAYS} days."
    else:
        readiness = "COLLECTING"
        note = f"Collecting toward {LIQ_PILOT_MIN_DAYS}d pilot / {LIQ_OOS_MIN_DAYS}d OOS thresholds."

    remaining_days, est_180d_date, _ = _estimate_target_dates(
        last_date, unique_days, date_span_days, LIQ_OOS_MIN_DAYS
    )

    return {
        "stream": "liquidation_archive",
        "directory": str(root),
        "exists": True,
        "total_files": len(file_records),
        "file_types": dict(sorted(file_types.items())),
        "total_size_bytes": total_bytes,
        "total_size_mb": total_size_mb,
        "total_size_gb": total_size_gb,
        "heartbeat": hb_info,
        "first_date": first_date.isoformat() if first_date else None,
        "last_date": last_date.isoformat() if last_date else None,
        "date_range": f"{first_date.isoformat()} -> {last_date.isoformat()}" if first_date and last_date else None,
        "date_span_days": date_span_days,
        "unique_days": unique_days,
        "daily_file_coverage_pct": daily_cov_pct,
        "coverage_scope": coverage_scope,
        "total_parsed_records": total_parsed_records,
        "parse_errors": parse_errors,
        "unique_symbols": sorted(symbols),
        "by_stream": by_stream_summary,
        "disk_growth_mb_per_day": growth_mb_per_day,
        "recent_7d_mb_per_day": recent_7d_mb_per_day,
        "drive_capacity_gb": float(drive_gb),
        "disk_target_pct": float(target_disk_pct),
        "disk_target_gb": round(target_gb, 2),
        "projected_days_to_80pct_45gb": projected_days_80,
        "projected_days_to_80pct_45gb_with_20gb_base": projected_days_20gb_base,
        "host_disk_usage": host_disk,
        "readiness_status": readiness,
        "days_remaining_to_180": remaining_days,
        "estimated_180d_date": est_180d_date,
        "readiness_note": note,
    }


def run_audit(
    *,
    xex_dir: str | Path,
    deribit_dir: str | Path,
    liq_dir: str | Path,
    drive_gb: float = DEFAULT_DRIVE_GB,
    baseline_used_gb: float = 0.0,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run all three goldmine stream audits and assemble the combined report."""
    ref_now = _resolve_now(now)
    xex = audit_xex_crowd(xex_dir, now=ref_now)
    deribit = audit_deribit_quotes(deribit_dir, now=ref_now)
    liq = audit_liquidation_archive(
        liq_dir,
        drive_gb=drive_gb,
        baseline_used_gb=baseline_used_gb,
        now=ref_now,
    )
    streams = {
        "xex_crowd": xex,
        "deribit_quotes": deribit,
        "liquidation_archive": liq,
    }
    by_status: dict[str, list[str]] = {
        "READY_FOR_OOS": [],
        "PILOT_READY": [],
        "COLLECTING": [],
        "MISSING": [],
    }
    for name, section in streams.items():
        by_status.setdefault(section["readiness_status"], []).append(name)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": ref_now.isoformat(),
        "overall_summary": {
            "ready_for_oos_streams": by_status["READY_FOR_OOS"],
            "pilot_ready_streams": by_status["PILOT_READY"],
            "collecting_streams": by_status["COLLECTING"],
            "missing_streams": by_status["MISSING"],
        },
        "streams": streams,
    }


def _fmt_proj_days(days: float | None) -> str:
    return f"{days:.1f} d" if days is not None else "n/a"


def _fmt_eta(status: str, eta: str | None) -> str:
    if eta:
        return eta
    return "target met" if status == "READY_FOR_OOS" else "n/a"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a concise Markdown readiness report from `run_audit()` output."""
    streams = report["streams"]
    xex = streams["xex_crowd"]
    der = streams["deribit_quotes"]
    liq = streams["liquidation_archive"]
    hb = liq["heartbeat"]
    hb_age = f"{hb['age_minutes']:.1f} min" if hb["age_minutes"] is not None else "n/a"

    lines = [
        "# Proprietary Data Goldmine Readiness Audit",
        "",
        f"- **Generated (UTC):** `{report['generated_at']}`",
        f"- **Schema:** `{report['schema_version']}`",
        f"- **READY_FOR_OOS:** {', '.join(report['overall_summary']['ready_for_oos_streams']) or 'none'}",
        f"- **PILOT_READY:** {', '.join(report['overall_summary']['pilot_ready_streams']) or 'none'}",
        f"- **COLLECTING:** {', '.join(report['overall_summary']['collecting_streams']) or 'none'}",
        f"- **MISSING:** {', '.join(report['overall_summary']['missing_streams']) or 'none'}",
        "",
        "## Executive Summary",
        "",
        "| Stream | Status | Files | Size (MB) | Unique Days | Coverage | Target / ETA |",
        "|---|---|---:|---:|---:|---:|---|",
        (
            f"| xex_crowd | {xex['readiness_status']} | {xex['total_files']} | "
            f"{xex['total_size_mb']:.2f} | {xex['unique_days']} | "
            f"{xex['hourly_coverage_pct']:.1f}% (hourly) | "
            f"{_fmt_eta(xex['readiness_status'], xex['estimated_180d_date'])} |"
        ),
        (
            f"| deribit_quotes | {der['readiness_status']} | {der['total_files']} | "
            f"{der['total_size_mb']:.2f} | {der['unique_days']} | "
            f"{der['clean_friday_10_utc_snapshots']} clean Fri 10UTC ({der['hourly_coverage_pct']:.1f}% hr) | "
            f"{_fmt_eta(der['readiness_status'], der['estimated_ready_date'])} |"
        ),
        (
            f"| liquidation_archive | {liq['readiness_status']} | {liq['total_files']} | "
            f"{liq['total_size_mb']:.2f} | {liq['unique_days']} | "
            f"{liq['daily_file_coverage_pct']:.1f}% (daily) | "
            f"{_fmt_eta(liq['readiness_status'], liq['estimated_180d_date'])} |"
        ),
        "",
        "## 1. Cross-Exchange Crowd (`xex_crowd`)",
        "",
        f"- **Directory:** `{xex['directory']}` (exists: `{xex['exists']}`)",
        f"- **Date Range:** `{xex['date_range'] or 'n/a'}` ({xex['unique_days']} unique UTC days / {xex['calendar_span_days']} span days)",
        f"- **Exchanges ({len(xex['unique_exchanges'])}):** {', '.join(xex['unique_exchanges']) or 'none'}",
        f"- **Symbols ({len(xex['unique_symbols'])}):** {', '.join(xex['unique_symbols']) or 'none'}",
        f"- **Records / Errors:** {xex['total_records']} records, {xex['error_null_count']} errors/nulls (`{xex['error_null_ratio'] * 100:.2f}%`)",
        f"- **Hourly Coverage:** {xex['observed_hours']} / {xex['expected_hours']} hours (`{xex['hourly_coverage_pct']:.2f}%`, gaps: {xex['hourly_gap_count']}, longest gap: {xex['longest_gap_hours']}h)",
        f"- **Readiness:** `{xex['readiness_status']}` - {xex['readiness_note']}",
        f"- **180d ETA:** `{xex['estimated_180d_date'] or 'n/a'}` (observed-rate ETA: `{xex['estimated_180d_date_at_observed_rate'] or 'n/a'}`)",
        "",
        "## 2. Deribit Option Quotes (`deribit_quotes`)",
        "",
        f"- **Directory:** `{der['directory']}` (exists: `{der['exists']}`)",
        f"- **Date Range:** `{der['date_range'] or 'n/a'}` ({der['unique_days']} unique UTC days / {der['calendar_span_days']} span days)",
        f"- **Currencies:** {', '.join(der['unique_currencies']) or 'none'}",
        f"- **Friday 10:00 UTC Snapshots:** {der['clean_friday_10_utc_snapshots']} clean / {der['unique_friday_10_utc_snapshots']} observed (expected in span: {der['expected_fridays_in_span']}, `{der['friday_10_utc_coverage_pct']:.2f}%`)",
        f"- **Hourly Coverage:** {der['observed_hours']} / {der['expected_hours']} hours (`{der['hourly_coverage_pct']:.2f}%`, gaps: {der['hourly_gap_count']})",
        f"- **Quote Quality:** {der['total_snapshots']} snapshots ({der['failed_snapshots']} failed, {der['empty_snapshots']} empty), {der['total_quote_rows']} option rows ({der['null_quote_rows']} null bid/ask, combined null/empty rate `{der['null_empty_quote_rate'] * 100:.2f}%`)",
        f"- **Readiness:** `{der['readiness_status']}` - {der['readiness_note']}",
        f"- **26-Friday ETA:** `{der['estimated_ready_date'] or 'n/a'}`",
        "",
        "## 3. Liquidation & Stream Archive (`liquidation_archive`)",
        "",
        f"- **Directory:** `{liq['directory']}` (exists: `{liq['exists']}`)",
        f"- **Heartbeat:** `{hb['freshness']}` (status: `{hb['status'] or 'n/a'}`, age: `{hb_age}`, updated_at: `{hb['updated_at'] or 'n/a'}`)",
        f"- **Files & Size:** {liq['total_files']} files ({liq['file_types']}), `{liq['total_size_mb']:.2f} MB` (`{liq['total_size_gb']:.4f} GB`)",
        f"- **Date Span & Coverage:** `{liq['date_range'] or 'n/a'}` ({liq['unique_days']} / {liq['date_span_days']} days = `{liq['daily_file_coverage_pct']:.2f}%`, scope: `{liq['coverage_scope']}`)",
        f"- **Symbols:** {', '.join(liq['unique_symbols']) or 'none'} (parsed records: {liq['total_parsed_records']}, parse errors: {liq['parse_errors']})",
        f"- **Disk Growth:** `{liq['disk_growth_mb_per_day']:.4f} MB/day` (recent 7d: `{liq['recent_7d_mb_per_day']:.4f} MB/day`)",
        f"- **80% Disk Projection ({liq['drive_capacity_gb']:.0f} GB drive = {liq['disk_target_gb']:.1f} GB cap):** `{_fmt_proj_days(liq['projected_days_to_80pct_45gb'])}` (assuming 20 GB `/opt/tradebot` base: `{_fmt_proj_days(liq['projected_days_to_80pct_45gb_with_20gb_base'])}`)",
        f"- **Readiness:** `{liq['readiness_status']}` - {liq['readiness_note']}",
        f"- **180d ETA:** `{liq['estimated_180d_date'] or 'n/a'}`",
    ]
    if liq["host_disk_usage"]:
        hd = liq["host_disk_usage"]
        lines.append(
            f"- **Host Drive Usage:** {hd['used_gb']:.2f} / {hd['total_gb']:.2f} GB ({hd['used_pct']:.1f}% used, {hd['free_gb']:.2f} GB free)"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xex-dir", default="data/xex_crowd_live", help="Path to xex_crowd JSONL directory")
    parser.add_argument("--deribit-dir", default="data/deribit_quotes_live", help="Path to deribit_quotes JSONL directory")
    parser.add_argument("--liq-dir", default="data/stream_archive", help="Path to liquidation/stream archive directory")
    parser.add_argument("--out-json", default=None, help="Optional output path for JSON audit report")
    parser.add_argument("--out-md", default=None, help="Optional output path for Markdown audit report")
    parser.add_argument("--drive-gb", type=float, default=DEFAULT_DRIVE_GB, help="Server drive size in GB for 80%% projection (default: 45.0)")
    parser.add_argument("--baseline-used-gb", type=float, default=0.0, help="Existing non-archive disk usage in GB (default: 0.0)")
    parser.add_argument("--now", default=None, help="Optional ISO-8601 UTC timestamp override for deterministic runs")
    args = parser.parse_args(argv)

    ref_now = _parse_ts(args.now) if args.now else None
    report = run_audit(
        xex_dir=args.xex_dir,
        deribit_dir=args.deribit_dir,
        liq_dir=args.liq_dir,
        drive_gb=args.drive_gb,
        baseline_used_gb=args.baseline_used_gb,
        now=ref_now,
    )
    json_text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json_text + "\n", encoding="utf-8")
    if args.out_md:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_markdown_report(report), encoding="utf-8")
    print(json_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
