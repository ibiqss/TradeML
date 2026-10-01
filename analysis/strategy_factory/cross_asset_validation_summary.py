# -*- coding: utf-8 -*-
"""Summarize one frozen 1h blueprint across available assets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.strategy_factory.research_contracts import validate_report_contract  # noqa: E402


DEFAULT_REPORT_DIR = Path("analysis/reports")
DEFAULT_BLUEPRINT = "premium_breakout_acceptance_downtrend_short_followthrough_1bar"
DEFAULT_SYMBOLS = ("SOL", "BTC", "ETH")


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


def validation_report_path(symbol: str, blueprint_id: str, report_dir: str | Path = DEFAULT_REPORT_DIR) -> Path:
    prefix = "" if symbol.upper() == "SOL" else f"{symbol.upper()}_"
    return Path(report_dir) / f"{prefix}{blueprint_id}_validation_report.json"


def load_validation_report(path: str | Path, symbol: str, blueprint_id: str) -> dict[str, Any] | None:
    item = Path(path)
    if not item.exists():
        return None
    try:
        report = json.loads(item.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    ok, _reason = validate_report_contract(
        report,
        "strategy_blueprint_validation_v1",
        symbol=symbol,
        timeframe="1h",
    )
    if not ok:
        return None
    blueprint = report.get("blueprint", {})
    if str(blueprint.get("id")) != blueprint_id:
        return None
    return report


def summarize_validation_report(report: dict[str, Any] | None, symbol: str, blueprint_id: str) -> dict[str, Any]:
    if report is None:
        return {
            "symbol": symbol.upper(),
            "blueprint_id": blueprint_id,
            "status": "MISSING",
            "decision": "MISSING_REPORT",
        }
    execution = report.get("execution", {})
    metrics = execution.get("validation_metrics") or {}
    gate = execution.get("gate_result") or {}
    return {
        "symbol": symbol.upper(),
        "blueprint_id": blueprint_id,
        "status": execution.get("status"),
        "decision": gate.get("decision"),
        "reason": gate.get("reason"),
        "failed_gates": gate.get("failed_gates", []),
        "signals": int(execution.get("signal_count", 0) or 0),
        "closed_trades": int(metrics.get("closed_trades", 0) or 0),
        "profit_factor": float(metrics.get("profit_factor", 0.0) or 0.0),
        "total_pnl_pct": float(metrics.get("total_pnl_pct", 0.0) or 0.0),
        "recent_120d_pnl_pct": float(metrics.get("recent_120d_pnl_pct", 0.0) or 0.0),
        "holdout_pnl_pct": float(metrics.get("holdout_pnl_pct", 0.0) or 0.0),
        "stress_pnl_pct": float(metrics.get("stress_pnl_pct", 0.0) or 0.0),
        "max_drawdown_pct": float(metrics.get("max_drawdown_pct", 0.0) or 0.0),
        "shifted_random_control_lift": bool(metrics.get("shifted_random_control_lift", False)),
        "walk_forward_pass": bool(metrics.get("walk_forward_pass", False)),
        "monte_carlo_pass": bool(metrics.get("monte_carlo_pass", False)),
        "scenario_stress_pass": bool(metrics.get("scenario_stress_pass", False)),
    }


def classify_cross_asset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [row for row in rows if row.get("status") != "MISSING"]
    research_more = [row for row in usable if row.get("decision") == "RESEARCH_MORE"]
    passed_like = [
        row
        for row in usable
        if row.get("decision") == "RESEARCH_MORE"
        and row.get("profit_factor", 0.0) >= 1.2
        and row.get("holdout_pnl_pct", 0.0) > 0
        and row.get("stress_pnl_pct", 0.0) > 0
        and row.get("shifted_random_control_lift") is True
    ]
    sol = next((row for row in usable if row.get("symbol") == "SOL"), None)
    non_sol_passed = [row for row in passed_like if row.get("symbol") != "SOL"]

    if sol and sol.get("decision") == "RESEARCH_MORE" and not non_sol_passed:
        decision = "SOL_SPECIFIC_RESEARCH_MORE"
        reason = "SOL shows an edge-like profile, but BTC/ETH do not confirm cross-asset robustness."
    elif sol and sol.get("decision") == "RESEARCH_MORE" and non_sol_passed:
        decision = "CROSS_ASSET_CONFIRMED_RESEARCH_MORE"
        reason = "SOL and at least one non-SOL asset show edge-like validation profiles."
    elif research_more:
        decision = "NON_SOL_ONLY_RESEARCH_MORE"
        reason = "A non-SOL asset passed research-more conditions, but SOL did not."
    else:
        decision = "NO_CROSS_ASSET_EDGE"
        reason = "No asset produced a research-more validation profile."

    return {
        "decision": decision,
        "reason": reason,
        "assets_evaluated": len(usable),
        "research_more_assets": [row["symbol"] for row in research_more],
        "cross_asset_confirming_assets": [row["symbol"] for row in non_sol_passed],
    }


def build_report(
    blueprint_id: str = DEFAULT_BLUEPRINT,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    report_dir: str | Path = DEFAULT_REPORT_DIR,
) -> dict[str, Any]:
    rows = []
    for symbol in symbols:
        path = validation_report_path(symbol, blueprint_id, report_dir)
        rows.append(summarize_validation_report(load_validation_report(path, symbol, blueprint_id), symbol, blueprint_id))
    classification = classify_cross_asset(rows)
    return {
        "schema_version": "cross_asset_validation_summary_v1",
        "report": "CROSS_ASSET_VALIDATION_SUMMARY",
        "generated_at_utc": utc_run_id("cross_asset_validation_summary", "MULTI", "1h"),
        "timeframe": "1h",
        "blueprint_id": blueprint_id,
        "symbols": [symbol.upper() for symbol in symbols],
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "rows": rows,
        "classification": classification,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize frozen 1h blueprint validation across assets")
    parser.add_argument("--blueprint", default=DEFAULT_BLUEPRINT)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--save", default="analysis/reports/cross_asset_premium_breakout_validation_summary.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.blueprint, tuple(args.symbols), args.report_dir)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | {report['blueprint_id']} | {report['classification']['decision']}")
    for row in report["rows"]:
        print(
            f"  {row['symbol']}: {row['decision']} | trades={row.get('closed_trades', 0)} "
            f"pf={float(row.get('profit_factor', 0.0) or 0.0):.2f} "
            f"pnl={float(row.get('total_pnl_pct', 0.0) or 0.0):+.2f}% "
            f"holdout={float(row.get('holdout_pnl_pct', 0.0) or 0.0):+.2f}% "
            f"stress={float(row.get('stress_pnl_pct', 0.0) or 0.0):+.2f}%"
        )
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("cross_asset_validation_summary", "MULTI", "1h"),
            run_type="cross_asset_validation_summary",
            symbol=str(args.symbols[0]).upper(),
            timeframe="1h",
            data_dir=Path("data/historical"),
            script="analysis/strategy_factory/cross_asset_validation_summary.py",
            params={
                "blueprint": args.blueprint,
                "symbols": args.symbols,
                "report_dir": args.report_dir,
                "manifest_data_symbol": str(args.symbols[0]).upper(),
                "research_only": True,
            },
            result=report["classification"],
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
