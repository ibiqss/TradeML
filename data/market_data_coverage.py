# -*- coding: utf-8 -*-
"""Audit the exact BTC/ETH/SOL research-data coverage contract.

The report separates current causal inputs from stale teacher labels and
event-sparse live archives.  Missing data is never interpreted as a zero.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


SYMBOLS = ("BTC", "ETH", "SOL")


@dataclass(frozen=True)
class SourceSpec:
    name: str
    path: Path
    timestamp_column: str
    frequency: str
    role: str = "current_input"
    required: bool = True


def _as_of(value: str | None) -> pd.Timestamp:
    if value:
        parsed = pd.Timestamp(value)
    else:
        now = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)
        parsed = now.normalize() - pd.Timedelta(minutes=5)
    if parsed.tzinfo is not None:
        parsed = parsed.tz_convert("UTC").tz_localize(None)
    return parsed


def _specs(symbol: str, root: Path = Path(".")) -> list[SourceSpec]:
    pair = f"{symbol}USDT"
    data = root / "data"
    return [
        SourceSpec("futures_candles_1h", data / f"historical/{pair}_1h.parquet", "timestamp", "1h"),
        SourceSpec("futures_candles_5m", data / f"historical/{pair}_5m.parquet", "timestamp", "5min"),
        SourceSpec("spot_candles_1h", data / f"spot_historical/{pair}_1h.parquet", "timestamp", "1h"),
        SourceSpec("futures_metrics_5m", data / f"futures_context/{pair}_metrics_5m.parquet", "create_time", "5min"),
        SourceSpec("futures_aggtrades_1h", data / f"microstructure/{pair}_aggtrades_1h.parquet", "timestamp", "1h"),
        SourceSpec("futures_aggtrades_5m", data / f"microstructure/{pair}_aggtrades_5m.parquet", "timestamp", "5min"),
        SourceSpec("spot_aggtrades_1h", data / f"microstructure_spot/{pair}_aggtrades_1h.parquet", "timestamp", "1h"),
        SourceSpec("spot_aggtrades_5m", data / f"microstructure_spot/{pair}_aggtrades_5m.parquet", "timestamp", "5min"),
        SourceSpec("bookdepth_1h", data / f"orderbook_context/{pair}_bookdepth_1h.parquet", "timestamp", "1h"),
        SourceSpec("funding", data / f"futures_context/{pair}_funding.parquet", "timestamp", "8h"),
        SourceSpec("premium_index_1h", data / f"futures_context/{pair}_premium_index_1h.parquet", "timestamp", "1h"),
        SourceSpec("mark_price_1h", data / f"futures_context/{pair}_mark_price_1h.parquet", "timestamp", "1h"),
        SourceSpec("index_price_1h", data / f"futures_context/{pair}_index_price_1h.parquet", "timestamp", "1h"),
        SourceSpec(
            "coinm_liquidation_teacher_1h",
            data / f"liquidation_labels/{symbol}USD_PERP_liquidations_1h.parquet",
            "timestamp",
            "1h",
            role="historical_teacher_event_sparse",
            required=False,
        ),
    ]


def _inspect(spec: SourceSpec, *, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    base = {
        "name": spec.name,
        "path": str(spec.path),
        "role": spec.role,
        "required": spec.required,
        "frequency": spec.frequency,
    }
    if not spec.path.exists():
        return {**base, "status": "MISSING", "rows": 0, "warning": "FILE_MISSING"}
    try:
        frame = pd.read_parquet(spec.path)
    except Exception as exc:  # pragma: no cover - operational corruption path
        return {
            **base,
            "status": "CORRUPT",
            "rows": 0,
            "warning": f"{type(exc).__name__}: {exc}",
        }
    if spec.timestamp_column not in frame.columns:
        return {
            **base,
            "status": "CORRUPT",
            "rows": int(len(frame)),
            "warning": f"timestamp column missing: {spec.timestamp_column}",
        }
    timestamps = pd.to_datetime(frame[spec.timestamp_column], errors="coerce", utc=True).dt.tz_localize(None)
    timestamps = pd.DatetimeIndex(timestamps.dropna()).sort_values().drop_duplicates()
    if len(timestamps) == 0:
        return {**base, "status": "EMPTY", "rows": int(len(frame)), "warning": "NO_VALID_TIMESTAMPS"}
    result: dict[str, Any] = {
        **base,
        "rows": int(len(frame)),
        "start": timestamps.min().isoformat(),
        "end": timestamps.max().isoformat(),
        "duplicate_timestamps": int(
            pd.to_datetime(frame[spec.timestamp_column], errors="coerce").duplicated().sum()
        ),
    }
    if spec.role == "historical_teacher_event_sparse":
        result.update(
            status="TEACHER_ONLY",
            warning="EVENT_SPARSE_STALE_COINM_LABEL; absence is not zero",
            current_window_rows=int(((timestamps >= start) & (timestamps <= end)).sum()),
        )
        return result

    aligned_start = start.ceil(spec.frequency)
    aligned_end = end.floor(spec.frequency)
    expected = pd.date_range(aligned_start, aligned_end, freq=spec.frequency)
    # Some official endpoints timestamp a scheduled observation a few
    # milliseconds after its nominal boundary (for example funding at
    # 16:00:00.005).  Align first, then apply the audit window; filtering raw
    # timestamps first creates a false missing bar at the right edge.
    observed = timestamps.floor(spec.frequency)
    observed = observed[(observed >= aligned_start) & (observed <= aligned_end)]
    missing = expected.difference(observed)
    completeness = float((len(expected) - len(missing)) / len(expected)) if len(expected) else 0.0
    freshness_periods = int(max(0, round((aligned_end - timestamps.max()) / pd.Timedelta(spec.frequency))))
    if completeness >= 0.995 and freshness_periods <= 1:
        status = "PASS"
        warning = None
    elif completeness >= 0.95 and freshness_periods <= 24:
        status = "WARN"
        warning = "GAPS_OR_FRESHNESS_LAG"
    else:
        status = "FAIL"
        warning = "INSUFFICIENT_CURRENT_COVERAGE"
    result.update(
        status=status,
        warning=warning,
        window_start=aligned_start.isoformat(),
        window_end=aligned_end.isoformat(),
        expected_rows=int(len(expected)),
        observed_rows=int(len(observed)),
        missing_rows=int(len(missing)),
        completeness=completeness,
        freshness_periods=freshness_periods,
        missing_preview=[item.isoformat() for item in missing[:20]],
    )
    return result


def _stream_archive_summary(root: Path) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for stream in ("forceOrder", "flow", "depth", "aggTrade"):
        stream_root = root / stream
        files = list(stream_root.rglob("*.jsonl")) if stream_root.exists() else []
        latest = max((path.stat().st_mtime for path in files), default=None)
        by_symbol: dict[str, dict[str, int]] = {}
        for path in files:
            parts = path.relative_to(stream_root).parts
            symbol = None
            if stream in {"forceOrder", "aggTrade"} and len(parts) > 1:
                symbol = parts[0]
            elif stream == "flow" and len(parts) > 3:
                symbol = parts[1]
            elif stream == "depth" and len(parts) > 2:
                symbol = parts[0]
            if not symbol:
                symbol = "LEGACY_UNSCOPED"
            item = by_symbol.setdefault(symbol, {"files": 0, "bytes": 0})
            item["files"] += 1
            item["bytes"] += int(path.stat().st_size)
        rows[stream] = {
            "files": len(files),
            "bytes": int(sum(path.stat().st_size for path in files)),
            "latest_mtime": datetime.fromtimestamp(latest, timezone.utc).isoformat() if latest else None,
            "status": "COLLECTING" if files else "NOT_YET_OBSERVED",
            "event_sparse": stream == "forceOrder",
            "by_symbol": by_symbol,
        }
    return rows


def audit(*, symbols: list[str], days: int, as_of: str | None, root: Path) -> dict[str, Any]:
    end = _as_of(as_of)
    # The audit window is open on the left and closed on the right.  Advancing
    # by one nanosecond before per-source ``ceil`` prevents an exact 5M
    # boundary from creating 180 days plus one expected bar.
    start = end - pd.Timedelta(days=int(days)) + pd.Timedelta(nanoseconds=1)
    result: dict[str, Any] = {
        "schema_version": "market_data_coverage_v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "window": {
            "days": int(days),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "start_exclusive": (end - pd.Timedelta(days=int(days))).isoformat(),
            "end_inclusive": end.isoformat(),
        },
        "symbols": {},
        "stream_archive": _stream_archive_summary(root / "data/stream_archive"),
        "semantics": {
            "missing_is_zero": False,
            "coinm_liquidation_is_current_usdm_signal": False,
            "bookdepth_is_raw_l2_reconstruction": False,
            "force_order_stream_is_event_sparse_snapshot": True,
        },
    }
    required_failures = 0
    for symbol in symbols:
        rows = [_inspect(spec, start=start, end=end) for spec in _specs(symbol, root)]
        required_failures += sum(
            1 for row in rows if row["required"] and row["status"] in {"MISSING", "EMPTY", "CORRUPT", "FAIL"}
        )
        result["symbols"][symbol] = rows
    result["required_failure_count"] = required_failures
    result["status"] = "PASS" if required_failures == 0 else "FAIL"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(SYMBOLS))
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--as-of", default="")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--save", default="analysis/reports/market_data_coverage.json")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    report = audit(
        symbols=[str(item).upper() for item in args.symbols],
        days=args.days,
        as_of=args.as_of or None,
        root=args.root,
    )
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for symbol, rows in report["symbols"].items():
        failed = [row["name"] for row in rows if row["required"] and row["status"] not in {"PASS", "WARN"}]
        print(f"{symbol}: {'PASS' if not failed else 'FAIL'} required_failures={failed}")
    print(f"Saved: {path}")
    if args.strict and report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
