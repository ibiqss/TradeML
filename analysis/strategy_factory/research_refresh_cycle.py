# -*- coding: utf-8 -*-
"""Refresh 1h research data and rerun the frozen incubation cycle.

This is an operational research helper. It updates the active 1h evidence
inputs, then runs the frozen incubation cycle. It does not create live configs,
approved strategies, or strategy candidate files.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.strategy_factory.edge_incubation_cycle import (  # noqa: E402
    DEFAULT_BLUEPRINT,
    DEFAULT_REPORT_DIR,
    DEFAULT_SYMBOLS,
    run_incubation_cycle,
)
from data import update_aggtrades, update_futures_context, update_historical  # noqa: E402


HistoricalUpdater = Callable[..., Any]
FuturesUpdater = Callable[..., list[dict[str, Any]]]
MicrostructureUpdater = Callable[..., dict[str, Any]]
IncubationRunner = Callable[..., dict[str, Any]]


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, (dt.datetime, dt.date)):
        return value.isoformat()
    if value.__class__.__name__ == "Timestamp" and hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "shape") and hasattr(value, "empty"):
        return {
            "rows": int(getattr(value, "shape", [0])[0]),
            "empty": bool(getattr(value, "empty", True)),
        }
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def refresh_historical_data(
    *,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    timeframe: str = "1h",
    days: int = 900,
    output_format: str = "parquet",
    dry_run: bool = False,
    full: bool = False,
    updater: HistoricalUpdater = update_historical.update_symbol,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol in symbols:
        result = updater(
            symbol,
            days=days,
            timeframe=timeframe,
            full=full,
            output_format=output_format,
            dry_run=dry_run,
        )
        rows.append(
            {
                "symbol": symbol.upper(),
                "status": "PASS" if result is not None else "FAIL",
                "dry_run": bool(dry_run),
                "rows": int(getattr(result, "shape", [0])[0]) if result is not None else 0,
            }
        )
    return rows


def refresh_futures_context(
    *,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    context: str = "all",
    timeframe: str = "1h",
    days: int = 900,
    output_format: str = "parquet",
    dry_run: bool = False,
    full: bool = False,
    updater: FuturesUpdater = update_futures_context.update_all,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol in symbols:
        reports = updater(
            symbol,
            context=context,
            days=days,
            timeframe=timeframe,
            output_format=output_format,
            dry_run=dry_run,
            full=full,
        )
        failed = [item for item in reports if item.get("validation_errors")]
        rows.append(
            {
                "symbol": symbol.upper(),
                "status": "PASS" if not failed else "FAIL",
                "dry_run": bool(dry_run),
                "contexts": [
                    {
                        "context": item.get("context"),
                        "fetched_rows": int(item.get("fetched_rows", 0) or 0),
                        "merged_rows": int(item.get("merged_rows", 0) or 0),
                        "validation_errors": item.get("validation_errors", []),
                        "coverage": item.get("coverage", {}),
                    }
                    for item in reports
                ],
            }
        )
    return rows


def refresh_microstructure_context(
    *,
    symbol: str = "SOL",
    days: int = 900,
    dry_run: bool = False,
    full: bool = False,
    max_fetch_days: int | None = None,
    sleep_s: float = 0.05,
    updater: MicrostructureUpdater = update_aggtrades.update_aggtrades,
) -> dict[str, Any]:
    report = updater(
        symbol,
        days=days,
        dry_run=dry_run,
        full=full,
        max_fetch_days=max_fetch_days,
        sleep_s=sleep_s,
    )
    return {
        "symbol": symbol.upper(),
        "status": "PASS" if int(report.get("error_count", 0) or 0) == 0 else "FAIL",
        "dry_run": bool(dry_run),
        "fetched_days": int(report.get("fetched_days", 0) or 0),
        "skipped_days": int(report.get("skipped_days", 0) or 0),
        "missing_day_count": int(report.get("missing_day_count", 0) or 0),
        "error_count": int(report.get("error_count", 0) or 0),
        "coverage": report.get("coverage", {}),
    }


def _refresh_status(
    historical: list[dict[str, Any]],
    futures: list[dict[str, Any]],
    microstructure: dict[str, Any] | None,
    *,
    skipped: bool,
) -> dict[str, Any]:
    if skipped:
        return {"status": "SKIPPED", "reason": "refresh skipped by user"}
    failures: list[str] = []
    failures.extend([f"historical:{row['symbol']}" for row in historical if row.get("status") != "PASS"])
    failures.extend([f"futures:{row['symbol']}" for row in futures if row.get("status") != "PASS"])
    if microstructure is not None and microstructure.get("status") != "PASS":
        failures.append(f"microstructure:{microstructure.get('symbol')}")
    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
    }


def run_research_refresh_cycle(
    *,
    symbol: str = "SOL",
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    blueprint_id: str = DEFAULT_BLUEPRINT,
    timeframe: str = "1h",
    days: int = 900,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    dry_run_refresh: bool = False,
    skip_refresh: bool = False,
    skip_microstructure: bool = False,
    aggtrade_max_fetch_days: int | None = None,
    historical_updater: HistoricalUpdater = update_historical.update_symbol,
    futures_updater: FuturesUpdater = update_futures_context.update_all,
    microstructure_updater: MicrostructureUpdater = update_aggtrades.update_aggtrades,
    incubation_runner: IncubationRunner = run_incubation_cycle,
) -> dict[str, Any]:
    historical: list[dict[str, Any]] = []
    futures: list[dict[str, Any]] = []
    microstructure: dict[str, Any] | None = None
    if not skip_refresh:
        historical = refresh_historical_data(
            symbols=symbols,
            timeframe=timeframe,
            days=days,
            dry_run=dry_run_refresh,
            updater=historical_updater,
        )
        futures = refresh_futures_context(
            symbols=symbols,
            timeframe=timeframe,
            days=days,
            dry_run=dry_run_refresh,
            updater=futures_updater,
        )
        if not skip_microstructure:
            microstructure = refresh_microstructure_context(
                symbol=symbol,
                days=days,
                dry_run=dry_run_refresh,
                max_fetch_days=aggtrade_max_fetch_days,
                updater=microstructure_updater,
            )
    refresh_status = _refresh_status(historical, futures, microstructure, skipped=skip_refresh)
    incubation = incubation_runner(
        symbol=symbol,
        blueprint_id=blueprint_id,
        symbols=symbols,
        data_dir="data/historical",
        report_dir=report_dir,
        reuse_existing_validation=False,
    )
    return {
        "schema_version": "research_refresh_cycle_v1",
        "report": "RESEARCH_REFRESH_CYCLE",
        "generated_at_utc": utc_run_id("research_refresh_cycle", symbol.upper(), timeframe),
        "symbol": symbol.upper(),
        "timeframe": timeframe,
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "refresh_status": refresh_status,
        "refresh": {
            "dry_run": bool(dry_run_refresh),
            "skip_refresh": bool(skip_refresh),
            "historical": historical,
            "futures_context": futures,
            "microstructure": microstructure,
        },
        "incubation_cycle": incubation,
        "strict_rules": [
            "no_live_config",
            "no_approved_strategy",
            "no_strategy_candidate_file",
            "no_threshold_tuning_to_force_sample",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh 1h research data then run frozen incubation cycle")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--blueprint", default=DEFAULT_BLUEPRINT)
    parser.add_argument("--days", type=int, default=900)
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--dry-run-refresh", action="store_true")
    parser.add_argument("--skip-refresh", action="store_true")
    parser.add_argument("--skip-microstructure", action="store_true")
    parser.add_argument("--aggtrade-max-fetch-days", type=int, default=0)
    parser.add_argument("--save", default="analysis/reports/research_refresh_cycle_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = run_research_refresh_cycle(
        symbol=args.symbol,
        symbols=tuple(args.symbols),
        blueprint_id=args.blueprint,
        days=args.days,
        report_dir=args.report_dir,
        dry_run_refresh=args.dry_run_refresh,
        skip_refresh=args.skip_refresh,
        skip_microstructure=args.skip_microstructure,
        aggtrade_max_fetch_days=args.aggtrade_max_fetch_days if args.aggtrade_max_fetch_days > 0 else None,
    )
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} | {report['symbol']} | refresh={report['refresh_status']['status']} | "
        f"incubation={report['incubation_cycle']['cycle_status']['state']}"
    )
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("research_refresh_cycle", args.symbol.upper(), "1h"),
            run_type="research_refresh_cycle",
            symbol=args.symbol.upper(),
            timeframe="1h",
            data_dir=Path("data/historical"),
            script="analysis/strategy_factory/research_refresh_cycle.py",
            params={
                "symbol": args.symbol.upper(),
                "symbols": args.symbols,
                "blueprint": args.blueprint,
                "days": args.days,
                "dry_run_refresh": bool(args.dry_run_refresh),
                "skip_refresh": bool(args.skip_refresh),
                "skip_microstructure": bool(args.skip_microstructure),
                "research_only": True,
            },
            result={
                "refresh_status": report["refresh_status"],
                "cycle_status": report["incubation_cycle"]["cycle_status"],
            },
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
