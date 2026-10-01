# -*- coding: utf-8 -*-
"""Run the frozen 1h candidate incubation evidence cycle.

The cycle is intentionally boring:

1. Optionally regenerate validation reports for the frozen blueprint.
2. Regenerate the cross-asset summary from those reports.
3. Regenerate the incubation monitor.

It never creates live configs, approved strategies, or strategy candidates.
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
from analysis.strategy_factory import cross_asset_validation_summary  # noqa: E402
from analysis.strategy_factory import edge_incubation_monitor  # noqa: E402
from analysis.strategy_factory import validation_harness  # noqa: E402
from analysis.strategy_factory.edge_incubation_monitor import DEFAULT_BLUEPRINT  # noqa: E402


DEFAULT_REPORT_DIR = Path("analysis/reports")
DEFAULT_SYMBOLS = ("SOL", "BTC", "ETH")


ValidationBuilder = Callable[..., dict[str, Any]]
CrossAssetBuilder = Callable[..., dict[str, Any]]
MonitorBuilder = Callable[..., dict[str, Any]]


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
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def validation_output_path(symbol: str, blueprint_id: str, report_dir: str | Path = DEFAULT_REPORT_DIR) -> Path:
    prefix = "" if symbol.upper() == "SOL" else f"{symbol.upper()}_"
    return Path(report_dir) / f"{prefix}{blueprint_id}_validation_report.json"


def _write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    item = Path(path)
    item.parent.mkdir(parents=True, exist_ok=True)
    item.write_text(json.dumps(_json_safe(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    return item


def run_validation_reports(
    *,
    blueprint_id: str = DEFAULT_BLUEPRINT,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    data_dir: str | Path = "data/historical",
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    random_runs: int = 30,
    holdout_ratio: float = 0.30,
    diagnostics_report_path: str | Path = validation_harness.DEFAULT_DIAGNOSTICS_REPORT,
    mechanism_dir: str | Path = validation_harness.DEFAULT_MECHANISM_DIR,
    reuse_existing_validation: bool = False,
    validation_builder: ValidationBuilder = validation_harness.build_report,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol in symbols:
        output_path = validation_output_path(symbol, blueprint_id, report_dir)
        if reuse_existing_validation and output_path.exists():
            rows.append(
                {
                    "symbol": symbol.upper(),
                    "status": "REUSED",
                    "path": str(output_path),
                }
            )
            continue
        report = validation_builder(
            blueprint_id=blueprint_id,
            symbol=symbol,
            data_dir=data_dir,
            random_runs=random_runs,
            holdout_ratio=holdout_ratio,
            diagnostics_report_path=diagnostics_report_path,
            mechanism_dir=mechanism_dir,
        )
        _write_json(output_path, report)
        execution = report.get("execution", {})
        gate = execution.get("gate_result", {}) or {}
        metrics = execution.get("validation_metrics", {}) or {}
        rows.append(
            {
                "symbol": symbol.upper(),
                "status": "GENERATED",
                "path": str(output_path),
                "decision": gate.get("decision"),
                "reason": gate.get("reason"),
                "closed_trades": int(metrics.get("closed_trades", 0) or 0),
                "profit_factor": float(metrics.get("profit_factor", 0.0) or 0.0),
            }
        )
    return rows


def run_incubation_cycle(
    *,
    symbol: str = "SOL",
    blueprint_id: str = DEFAULT_BLUEPRINT,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    data_dir: str | Path = "data/historical",
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    random_runs: int = 30,
    holdout_ratio: float = 0.30,
    diagnostics_report_path: str | Path = validation_harness.DEFAULT_DIAGNOSTICS_REPORT,
    mechanism_dir: str | Path = validation_harness.DEFAULT_MECHANISM_DIR,
    reuse_existing_validation: bool = False,
    validation_builder: ValidationBuilder = validation_harness.build_report,
    cross_asset_builder: CrossAssetBuilder = cross_asset_validation_summary.build_report,
    monitor_builder: MonitorBuilder = edge_incubation_monitor.build_report,
) -> dict[str, Any]:
    report_dir = Path(report_dir)
    validation_rows = run_validation_reports(
        blueprint_id=blueprint_id,
        symbols=symbols,
        data_dir=data_dir,
        report_dir=report_dir,
        random_runs=random_runs,
        holdout_ratio=holdout_ratio,
        diagnostics_report_path=diagnostics_report_path,
        mechanism_dir=mechanism_dir,
        reuse_existing_validation=reuse_existing_validation,
        validation_builder=validation_builder,
    )
    cross_asset_report = cross_asset_builder(blueprint_id, symbols, report_dir)
    cross_asset_path = report_dir / "cross_asset_premium_breakout_validation_summary.json"
    _write_json(cross_asset_path, cross_asset_report)
    monitor_report = monitor_builder(symbol, blueprint_id, report_dir, cross_asset_path)
    monitor_path = report_dir / "edge_incubation_monitor_report.json"
    _write_json(monitor_path, monitor_report)
    incubation = monitor_report.get("incubation_state", {})
    report = {
        "schema_version": "edge_incubation_cycle_v1",
        "report": "EDGE_INCUBATION_CYCLE",
        "generated_at_utc": utc_run_id("edge_incubation_cycle", symbol.upper(), "1h"),
        "symbol": symbol.upper(),
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint_id": blueprint_id,
        "symbols": [item.upper() for item in symbols],
        "reuse_existing_validation": bool(reuse_existing_validation),
        "validation_runs": validation_rows,
        "cross_asset_summary_path": str(cross_asset_path),
        "monitor_report_path": str(monitor_path),
        "cycle_status": {
            "state": incubation.get("state", "MISSING_EVIDENCE"),
            "action": incubation.get("action"),
            "reason": incubation.get("reason"),
            "strict_rules": incubation.get("strict_rules", []),
        },
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run frozen 1h edge incubation evidence cycle")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--blueprint", default=DEFAULT_BLUEPRINT)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--holdout-ratio", type=float, default=0.30)
    parser.add_argument("--diagnostics-report", default=str(validation_harness.DEFAULT_DIAGNOSTICS_REPORT))
    parser.add_argument("--mechanism-dir", default=str(validation_harness.DEFAULT_MECHANISM_DIR))
    parser.add_argument("--reuse-existing-validation", action="store_true")
    parser.add_argument("--save", default="analysis/reports/edge_incubation_cycle_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = run_incubation_cycle(
        symbol=args.symbol,
        blueprint_id=args.blueprint,
        symbols=tuple(args.symbols),
        data_dir=args.data_dir,
        report_dir=args.report_dir,
        random_runs=args.random_runs,
        holdout_ratio=args.holdout_ratio,
        diagnostics_report_path=args.diagnostics_report,
        mechanism_dir=args.mechanism_dir,
        reuse_existing_validation=args.reuse_existing_validation,
    )
    save_path = _write_json(args.save, report)
    state = report["cycle_status"]["state"]
    print(f"{report['report']} | {report['symbol']} | {report['blueprint_id']} | {state}")
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("edge_incubation_cycle", args.symbol.upper(), "1h"),
            run_type="edge_incubation_cycle",
            symbol=args.symbol.upper(),
            timeframe="1h",
            data_dir=Path(args.data_dir),
            script="analysis/strategy_factory/edge_incubation_cycle.py",
            params={
                "symbol": args.symbol.upper(),
                "blueprint": args.blueprint,
                "symbols": args.symbols,
                "random_runs": args.random_runs,
                "holdout_ratio": args.holdout_ratio,
                "reuse_existing_validation": bool(args.reuse_existing_validation),
                "research_only": True,
            },
            result=report["cycle_status"],
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
