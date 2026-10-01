# -*- coding: utf-8 -*-
"""Frozen 1h edge incubation monitor.

This module does not run a strategy, tune thresholds, or produce any live
artifact. It reads existing validation evidence and turns it into one explicit
incubation state so we stop re-litigating the same candidate by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import dataset_evidence, utc_run_id, write_manifest  # noqa: E402
from analysis.strategy_factory.blueprint import STANDARD_VALIDATION_GATES  # noqa: E402
from analysis.strategy_factory.research_contracts import (  # noqa: E402
    load_json_report,
    validate_report_contract,
)


DEFAULT_REPORT_DIR = Path("analysis/reports")
DEFAULT_BLUEPRINT = "premium_breakout_acceptance_downtrend_short_followthrough_1bar"
DEFAULT_CROSS_ASSET_REPORT = DEFAULT_REPORT_DIR / "cross_asset_premium_breakout_validation_summary.json"
MIN_ACTIVE_TRADES_PER_30D = 8.0
MAX_ACTIVE_DAYS_PER_TRADE = 4.0


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def validation_report_path(
    symbol: str = "SOL",
    blueprint_id: str = DEFAULT_BLUEPRINT,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
) -> Path:
    prefix = "" if symbol.upper() == "SOL" else f"{symbol.upper()}_"
    return Path(report_dir) / f"{prefix}{blueprint_id}_validation_report.json"


def load_candidate_validation(
    symbol: str = "SOL",
    blueprint_id: str = DEFAULT_BLUEPRINT,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
) -> dict[str, Any] | None:
    path = validation_report_path(symbol, blueprint_id, report_dir)
    report = load_json_report(path)
    ok, _reason = validate_report_contract(
        report,
        "strategy_blueprint_validation_v1",
        symbol=symbol,
        timeframe="1h",
    )
    if not ok:
        return None
    blueprint = report.get("blueprint", {}) if isinstance(report, dict) else {}
    if str(blueprint.get("id", "")) != blueprint_id:
        return None
    return report


def load_cross_asset_summary(
    path: str | Path = DEFAULT_CROSS_ASSET_REPORT,
    blueprint_id: str = DEFAULT_BLUEPRINT,
) -> dict[str, Any] | None:
    report = load_json_report(path)
    if not isinstance(report, dict):
        return None
    if report.get("schema_version") != "cross_asset_validation_summary_v1":
        return None
    if report.get("research_only") is not True:
        return None
    if report.get("live_promotion") is not False:
        return None
    if report.get("strategy_candidate_generation") is not False:
        return None
    if report.get("timeframe") != "1h":
        return None
    if str(report.get("blueprint_id", "")) != blueprint_id:
        return None
    return report


def _extract_validation_summary(report: dict[str, Any]) -> dict[str, Any]:
    execution = report.get("execution", {}) if isinstance(report, dict) else {}
    metrics = execution.get("validation_metrics") or {}
    gate = execution.get("gate_result") or {}
    return {
        "status": execution.get("status"),
        "decision": gate.get("decision"),
        "reason": gate.get("reason"),
        "failed_gates": list(gate.get("failed_gates", []) or []),
        "signals": int(execution.get("signal_count", 0) or 0),
        "closed_trades": int(metrics.get("closed_trades", metrics.get("filled_trades", 0)) or 0),
        "profit_factor": float(metrics.get("profit_factor", 0.0) or 0.0),
        "total_pnl_pct": float(metrics.get("total_pnl_pct", 0.0) or 0.0),
        "recent_120d_pnl_pct": float(metrics.get("recent_120d_pnl_pct", 0.0) or 0.0),
        "holdout_pnl_pct": float(metrics.get("holdout_pnl_pct", 0.0) or 0.0),
        "stress_pnl_pct": float(metrics.get("stress_pnl_pct", 0.0) or 0.0),
        "max_drawdown_pct": float(metrics.get("max_drawdown_pct", 999.0) or 999.0),
        "shifted_random_control_lift": bool(metrics.get("shifted_random_control_lift", False)),
        "backtest_ledger_audit_pass": bool(metrics.get("backtest_ledger_audit_pass", False)),
        "stress_backtest_ledger_audit_pass": bool(metrics.get("stress_backtest_ledger_audit_pass", False)),
        "walk_forward_pass": bool(metrics.get("walk_forward_pass", False)),
        "monte_carlo_pass": bool(metrics.get("monte_carlo_pass", False)),
        "scenario_stress_pass": bool(metrics.get("scenario_stress_pass", False)),
    }


def _core_edge_checks(summary: dict[str, Any]) -> dict[str, bool]:
    return {
        "profit_factor_pass": summary["profit_factor"] >= STANDARD_VALIDATION_GATES["min_profit_factor"],
        "recent_120d_positive": summary["recent_120d_pnl_pct"] > 0,
        "holdout_positive": summary["holdout_pnl_pct"] > 0,
        "stress_positive": summary["stress_pnl_pct"] > 0,
        "control_lift_pass": summary["shifted_random_control_lift"] is True,
        "ledger_audit_pass": summary["backtest_ledger_audit_pass"] is True,
        "stress_ledger_audit_pass": summary["stress_backtest_ledger_audit_pass"] is True,
        "walk_forward_pass": summary["walk_forward_pass"] is True,
        "monte_carlo_pass": summary["monte_carlo_pass"] is True,
        "scenario_stress_pass": summary["scenario_stress_pass"] is True,
        "drawdown_within_limit": summary["max_drawdown_pct"] <= STANDARD_VALIDATION_GATES["max_drawdown_pct"],
    }


def _coverage_days(data_evidence: dict[str, Any] | None) -> float | None:
    if not isinstance(data_evidence, dict):
        return None
    try:
        start = data_evidence.get("start")
        end = data_evidence.get("end")
        if not start or not end:
            return None
        return float((pd.Timestamp(end) - pd.Timestamp(start)) / pd.Timedelta(days=1))
    except Exception:
        return None


def _activity_metrics(summary: dict[str, Any], data_evidence: dict[str, Any] | None) -> dict[str, Any]:
    days = _coverage_days(data_evidence)
    trades = int(summary.get("closed_trades", 0) or 0)
    signals = int(summary.get("signals", 0) or 0)
    if not days or days <= 0:
        return {
            "coverage_days": days,
            "closed_trades_per_30d": None,
            "signals_per_30d": None,
            "avg_days_per_closed_trade": None,
            "active_frequency_pass": False,
        }
    trades_per_30d = float(trades / days * 30.0)
    signals_per_30d = float(signals / days * 30.0)
    avg_days = float(days / trades) if trades > 0 else None
    return {
        "coverage_days": days,
        "closed_trades_per_30d": trades_per_30d,
        "signals_per_30d": signals_per_30d,
        "avg_days_per_closed_trade": avg_days,
        "min_active_trades_per_30d": MIN_ACTIVE_TRADES_PER_30D,
        "max_active_days_per_trade": MAX_ACTIVE_DAYS_PER_TRADE,
        "active_frequency_pass": trades_per_30d >= MIN_ACTIVE_TRADES_PER_30D
        and avg_days is not None
        and avg_days <= MAX_ACTIVE_DAYS_PER_TRADE,
    }


def evaluate_incubation_state(
    validation_report: dict[str, Any] | None,
    cross_asset_report: dict[str, Any] | None = None,
    data_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if validation_report is None:
        return {
            "state": "MISSING_EVIDENCE",
            "reason": "Candidate validation report is missing or fails the research contract.",
            "action": "RUN_VALIDATION_FIRST",
            "failed_checks": ["validation_report"],
        }

    summary = _extract_validation_summary(validation_report)
    checks = _core_edge_checks(summary)
    failed_checks = [name for name, passed in checks.items() if not passed]
    min_trades = int(STANDARD_VALIDATION_GATES["min_closed_trades"])
    sample_gap = max(0, min_trades - summary["closed_trades"])
    cross_class = (cross_asset_report or {}).get("classification", {}) if isinstance(cross_asset_report, dict) else {}
    cross_decision = cross_class.get("decision", "MISSING_CROSS_ASSET_SUMMARY")
    activity = _activity_metrics(summary, data_evidence)

    if summary["decision"] == "KILL" or summary["stress_pnl_pct"] <= 0 or summary["holdout_pnl_pct"] <= 0:
        state = "KILL_INCUBATION"
        reason = "Validation gate failed in holdout/stress or produced KILL."
        action = "ARCHIVE_OR_REWORK_MECHANISM"
    elif not failed_checks and not activity["active_frequency_pass"]:
        state = "INCUBATING_TOO_SPARSE_FOR_ACTIVE_1H"
        trades_per_30d = activity.get("closed_trades_per_30d")
        cadence = f"{trades_per_30d:.2f}" if trades_per_30d is not None else "unknown"
        reason = f"Edge-like checks pass, but cadence is too sparse for an active 1h system: {cadence} closed trades/30d."
        action = "KEEP_AS_RARE_SETUP_OR_FIND_HIGHER_CADENCE_MECHANISM"
    elif summary["closed_trades"] < min_trades:
        if summary["failed_gates"] == ["min_closed_trades"] and not failed_checks:
            state = "INCUBATING_INSUFFICIENT_SAMPLE"
            reason = f"All non-sample checks pass, but closed trades are {summary['closed_trades']} < {min_trades}."
            action = "FREEZE_AND_ACCUMULATE_MORE_EVIDENCE"
        else:
            state = "KILL_INCUBATION"
            reason = "Sample is insufficient and at least one non-sample edge check failed."
            action = "DO_NOT_RESCUE_WITH_THRESHOLD_TUNING"
    elif summary["decision"] == "RESEARCH_MORE" and not failed_checks:
        state = "READY_FOR_NEXT_VALIDATION_GATE"
        reason = "Candidate meets the standard research gates, but still remains research-only."
        action = "RUN_NEXT_VALIDATION_LAYER_NO_LIVE_PROMOTION"
    else:
        state = "KILL_INCUBATION"
        reason = "Candidate does not cleanly pass the frozen incubation checks."
        action = "ARCHIVE_OR_REWORK_MECHANISM"

    warnings: list[str] = []
    if cross_decision == "SOL_SPECIFIC_RESEARCH_MORE":
        warnings.append("Cross-asset check did not confirm BTC/ETH robustness; treat as SOL-specific.")
    elif cross_decision == "MISSING_CROSS_ASSET_SUMMARY":
        warnings.append("Cross-asset summary is missing; robustness evidence is incomplete.")
    elif cross_decision == "NO_CROSS_ASSET_EDGE":
        warnings.append("Cross-asset summary found no confirming edge profile.")

    return {
        "state": state,
        "reason": reason,
        "action": action,
        "validation_summary": summary,
        "checklist": checks,
        "failed_checks": failed_checks,
        "sample": {
            "minimum_closed_trades": min_trades,
            "closed_trades": summary["closed_trades"],
            "remaining_to_minimum": sample_gap,
        },
        "activity": activity,
        "cross_asset": {
            "decision": cross_decision,
            "reason": cross_class.get("reason"),
            "confirming_assets": cross_class.get("cross_asset_confirming_assets", []),
        },
        "warnings": warnings,
        "strict_rules": [
            "no_live_config",
            "no_approved_strategy",
            "no_strategy_candidate_file",
            "no_threshold_tuning_to_force_sample",
        ],
    }


def build_report(
    symbol: str = "SOL",
    blueprint_id: str = DEFAULT_BLUEPRINT,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
    cross_asset_report_path: str | Path = DEFAULT_CROSS_ASSET_REPORT,
    data_dir: str | Path = "data/historical",
) -> dict[str, Any]:
    validation = load_candidate_validation(symbol, blueprint_id, report_dir)
    cross_asset = load_cross_asset_summary(cross_asset_report_path, blueprint_id)
    data = dataset_evidence(symbol, Path(data_dir), "1h")
    incubation = evaluate_incubation_state(validation, cross_asset, data)
    blueprint = validation.get("blueprint", {}) if isinstance(validation, dict) else {}
    return {
        "schema_version": "edge_incubation_monitor_v1",
        "report": "EDGE_INCUBATION_MONITOR",
        "generated_at_utc": utc_run_id("edge_incubation_monitor", symbol.upper(), "1h"),
        "symbol": symbol.upper(),
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint_id": blueprint_id,
        "mechanism_id": blueprint.get("mechanism_id"),
        "mechanism_sha256": blueprint.get("mechanism_sha256"),
        "standard_validation_gates": STANDARD_VALIDATION_GATES,
        "activity_gates": {
            "min_active_trades_per_30d": MIN_ACTIVE_TRADES_PER_30D,
            "max_active_days_per_trade": MAX_ACTIVE_DAYS_PER_TRADE,
        },
        "evidence_sources": {
            "validation_report": str(validation_report_path(symbol, blueprint_id, report_dir)),
            "cross_asset_report": str(cross_asset_report_path),
            "historical_data": str((Path(data_dir) / f"{symbol.upper()}USDT_1h.parquet")),
        },
        "data": data,
        "incubation_state": incubation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a frozen 1h candidate incubation state")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--blueprint", default=DEFAULT_BLUEPRINT)
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--cross-asset-report", default=str(DEFAULT_CROSS_ASSET_REPORT))
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--save", default="analysis/reports/edge_incubation_monitor_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.blueprint, args.report_dir, args.cross_asset_report, args.data_dir)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    state = report["incubation_state"]["state"]
    sample = report["incubation_state"].get("sample", {})
    print(
        f"{report['report']} | {report['symbol']} | {report['blueprint_id']} | "
        f"{state} | trades={sample.get('closed_trades', 0)}/{sample.get('minimum_closed_trades', 0)}"
    )
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("edge_incubation_monitor", args.symbol.upper(), "1h"),
            run_type="edge_incubation_monitor",
            symbol=args.symbol.upper(),
            timeframe="1h",
            data_dir=Path("data/historical"),
            script="analysis/strategy_factory/edge_incubation_monitor.py",
            params={
                "symbol": args.symbol.upper(),
                "blueprint": args.blueprint,
                "report_dir": args.report_dir,
                "cross_asset_report": args.cross_asset_report,
                "data_dir": args.data_dir,
                "research_only": True,
            },
            result=report["incubation_state"],
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
