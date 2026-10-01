# -*- coding: utf-8 -*-
"""Integrity audit for the frozen established-liquidity breadth cohort."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.research_contracts import file_sha256  # noqa: E402
from data.historical_loader import load_historical_ohlcv, resolve_historical_path  # noqa: E402
from data.historical_schema import OUTPUT_COLUMNS  # noqa: E402


COHORT = ("BTC", "ETH", "BNB", "XRP", "ADA", "DOGE", "AVAX", "LINK", "DOT", "LTC")
TARGETS = ("SOL", "BTC", "ETH")
ALL_SYMBOLS = tuple(dict.fromkeys((*TARGETS, *COHORT)))
MIN_COMMON_DAYS = 890.0
MIN_SYMBOL_COMPLETENESS = 0.995


def _symbol_audit(symbol: str, data_dir: Path) -> tuple[dict[str, Any], pd.DatetimeIndex]:
    path = resolve_historical_path(symbol, data_dir, "1h")
    frame = load_historical_ohlcv(symbol, data_dir, "1h", index=False)
    timestamp = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], errors="coerce"))
    valid = timestamp.dropna().sort_values()
    expected = (
        pd.date_range(valid.min(), valid.max(), freq="h")
        if len(valid)
        else pd.DatetimeIndex([])
    )
    missing = expected.difference(valid)
    duplicate_count = int(timestamp.duplicated().sum())
    missing_columns = [col for col in OUTPUT_COLUMNS if col not in frame.columns]
    null_counts = {
        col: int(frame[col].isna().sum())
        for col in OUTPUT_COLUMNS
        if col in frame.columns and frame[col].isna().any()
    }
    return {
        "symbol": symbol,
        "path": str(path),
        "sha256": file_sha256(path),
        "rows": int(len(frame)),
        "start": valid.min().isoformat() if len(valid) else None,
        "end": valid.max().isoformat() if len(valid) else None,
        "duplicate_timestamps": duplicate_count,
        "missing_hour_count_native_span": int(len(missing)),
        "missing_columns": missing_columns,
        "null_counts": null_counts,
        "native_completeness": (
            float(len(valid.unique()) / len(expected)) if len(expected) else 0.0
        ),
    }, valid


def build_report(
    data_dir: str | Path = "data/historical",
) -> dict[str, Any]:
    root = Path(data_dir)
    rows = []
    indices: dict[str, pd.DatetimeIndex] = {}
    for symbol in ALL_SYMBOLS:
        row, index = _symbol_audit(symbol, root)
        rows.append(row)
        indices[symbol] = index

    common_start = max(index.min() for index in indices.values() if len(index))
    common_end = min(index.max() for index in indices.values() if len(index))
    common_index = pd.date_range(common_start, common_end, freq="h")
    common_days = float((common_end - common_start) / pd.Timedelta(days=1))
    common_coverage = {}
    for symbol, index in indices.items():
        overlap = common_index.intersection(index)
        common_coverage[symbol] = {
            "rows": int(len(overlap)),
            "expected_rows": int(len(common_index)),
            "completeness": float(len(overlap) / len(common_index)),
            "missing_hours": int(len(common_index.difference(index))),
        }

    exclusions = {
        target: [symbol for symbol in COHORT if symbol != target]
        for target in TARGETS
    }
    failures = []
    for row in rows:
        if row["duplicate_timestamps"]:
            failures.append(f"{row['symbol']}:duplicate_timestamps")
        if row["missing_columns"]:
            failures.append(f"{row['symbol']}:missing_columns")
        if row["null_counts"]:
            failures.append(f"{row['symbol']}:null_values")
    for symbol, coverage in common_coverage.items():
        if coverage["completeness"] < MIN_SYMBOL_COMPLETENESS:
            failures.append(f"{symbol}:common_completeness")
    if common_days < MIN_COMMON_DAYS:
        failures.append("common_history_too_short")
    for target, peers in exclusions.items():
        if target in peers:
            failures.append(f"{target}:target_exclusion_leak")

    return {
        "schema_version": "breadth_universe_audit_v1",
        "report": "FIXED_COHORT_BREADTH_UNIVERSE_AUDIT",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "cohort": list(COHORT),
        "targets": list(TARGETS),
        "target_excluded_peers": exclusions,
        "common_window": {
            "start": common_start.isoformat(),
            "end": common_end.isoformat(),
            "rows": int(len(common_index)),
            "days": common_days,
        },
        "symbols": rows,
        "common_coverage": common_coverage,
        "audit_status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "interpretation_limits": {
            "fixed_established_liquidity_cohort": True,
            "point_in_time_market_universe": False,
            "historical_market_wide_claim_allowed": False,
            "survivorship_bias_eliminated": False,
            "proof_of_concept_only": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument(
        "--save",
        default="analysis/reports/breadth_universe_audit_report.json",
    )
    args = parser.parse_args()
    report = build_report(args.data_dir)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"{report['report']} | {report['audit_status']} | "
        f"days={report['common_window']['days']:.2f} | "
        f"rows={report['common_window']['rows']} | failures={len(report['failures'])}"
    )
    print(f"Saved: {path}")
    if report["audit_status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
