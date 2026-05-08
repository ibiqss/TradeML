# -*- coding: utf-8 -*-
"""15m strategy workbench shell.

V1 deliberately separates strategy design from backtest execution. It loads only
completed blueprints, blocks incomplete ideas, and applies the fixed validation
gate contract to supplied metrics. It never writes live or candidate artifacts.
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

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402
from analysis.strategy_factory.blueprint import (  # noqa: E402
    STANDARD_VALIDATION_GATES,
    evaluate_validation_gates,
    load_blueprints,
    validate_blueprint,
)


DEFAULT_BLUEPRINT_DIR = Path("analysis/strategy_factory/blueprints")


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return value
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def evaluate_blueprint(blueprint: dict[str, Any]) -> dict[str, Any]:
    validation = validate_blueprint(blueprint)
    if not validation.complete:
        gate_result = {
            "decision": "BLOCKED",
            "reason": validation.reason,
            "failed_gates": list(validation.missing_fields),
            "gate_set": STANDARD_VALIDATION_GATES["gate_set"],
        }
    else:
        gate_result = evaluate_validation_gates(blueprint.get("validation_metrics"))

    return {
        "id": blueprint.get("id"),
        "name": blueprint.get("name", blueprint.get("id")),
        "source_path": blueprint.get("_source_path"),
        "timeframe": blueprint.get("timeframe", "15m"),
        "blueprint_validation": validation.to_dict(),
        "gate_result": gate_result,
        "decision": gate_result["decision"],
        "reason": gate_result["reason"],
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
    }


def build_report(
    symbol: str = "SOL",
    blueprint_dir: str | Path = DEFAULT_BLUEPRINT_DIR,
) -> dict[str, Any]:
    blueprints = load_blueprints(blueprint_dir)
    evaluations = [evaluate_blueprint(blueprint) for blueprint in blueprints]
    decision_counts: dict[str, int] = {}
    for row in evaluations:
        decision = str(row["decision"])
        decision_counts[decision] = decision_counts.get(decision, 0) + 1

    return {
        "schema_version": "strategy_workbench_15m_v1",
        "report": "SOL_STRATEGY_WORKBENCH_15M_V1",
        "generated_at_utc": utc_run_id("strategy_workbench_15m", symbol, "15m"),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "optimizer_scope": False,
        "blueprint_dir": str(blueprint_dir),
        "idea_policy": "ideas are not loaded as strategies; only blueprints/*.json are evaluated",
        "standard_validation_gates": STANDARD_VALIDATION_GATES,
        "blueprint_count": int(len(blueprints)),
        "decision_counts": decision_counts,
        "evaluations": evaluations,
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "symbol": report.get("symbol"),
        "blueprint_count": report.get("blueprint_count"),
        "decision_counts": report.get("decision_counts"),
        "strategy_candidate_generation": report.get("strategy_candidate_generation"),
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | blueprints={report['blueprint_count']}")
    for row in report.get("evaluations", []):
        print(f"  {row['id']}: {row['decision']} | {row['reason']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run research-only 15m strategy workbench")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--blueprint-dir", default=str(DEFAULT_BLUEPRINT_DIR))
    parser.add_argument("--save", default="analysis/reports/strategy_workbench_15m_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.symbol, args.blueprint_dir)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("strategy_workbench_15m", args.symbol, "15m"),
            run_type="strategy_workbench_15m",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path("data/historical"),
            script="analysis/strategy_factory/workbench_15m.py",
            params={"blueprint_dir": args.blueprint_dir, "research_only": True},
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
