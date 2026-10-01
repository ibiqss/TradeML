# -*- coding: utf-8 -*-
"""1h strategy workbench shell.

V1 deliberately separates strategy design from backtest execution. It loads only
completed blueprints, blocks incomplete ideas, and applies the fixed validation
gate contract to canonical validation reports. It never writes live or candidate
artifacts.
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
from analysis.strategy_factory.mechanism import (  # noqa: E402
    BLOCKED_NO_MECHANISM_REVIEW,
    NextAction,
    load_mechanisms,
)
from analysis.strategy_factory.research_contracts import (  # noqa: E402
    active_mechanism_hashes,
    validate_report_contract,
)


DEFAULT_BLUEPRINT_DIR = Path("analysis/strategy_factory/blueprints")
DEFAULT_MECHANISM_DIR = Path("analysis/strategy_factory/mechanisms")
DEFAULT_METRICS_DIR = Path("analysis/reports")
DEFAULT_DIAGNOSTICS_REPORT = Path("analysis/reports/mechanism_diagnostics_report.json")
ALLOWED_MECHANISM_ACTIONS = {
    NextAction.BLUEPRINT_READY.value,
    NextAction.REGIME_CONDITIONAL.value,
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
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


def load_validation_metrics(
    blueprint_id: str,
    metrics_dir: str | Path | None,
    blueprint: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Load validation metrics produced by validation_harness, when requested."""

    if not metrics_dir:
        return None
    path = Path(metrics_dir) / f"{blueprint_id}_validation_report.json"
    if not path.exists():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    ok, _reason = validate_report_contract(report, "strategy_blueprint_validation_v1", timeframe="1h")
    if not ok:
        return None
    report_blueprint = report.get("blueprint", {}) if isinstance(report, dict) else {}
    if str(report_blueprint.get("id", "")) != str(blueprint_id):
        return None
    if blueprint is not None:
        if str(report_blueprint.get("mechanism_id", "")) != str(blueprint.get("mechanism_id", "")):
            return None
        expected_hash = blueprint.get("mechanism_sha256")
        if expected_hash and report_blueprint.get("mechanism_sha256") != expected_hash:
            return None
    execution = report.get("execution", {}) if isinstance(report, dict) else {}
    metrics = execution.get("validation_metrics")
    if isinstance(metrics, dict):
        return metrics
    return None


def load_mechanism_lineage(
    blueprint: dict[str, Any],
    diagnostics_report_path: str | Path | None,
    mechanism_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    mechanism_id = str(blueprint.get("mechanism_id", "") or "")
    if not mechanism_id:
        return {
            "mechanism_id": None,
            "mechanism_review_status": "not_required",
            "diagnostics_status": "not_required",
            "allowed": True,
            "reason": "BLUEPRINT_ONLY_RESEARCH_ALLOWED",
        }
    if not diagnostics_report_path:
        return {
            "mechanism_id": mechanism_id,
            "mechanism_review_status": "missing",
            "diagnostics_status": "missing",
            "allowed": False,
            "reason": BLOCKED_NO_MECHANISM_REVIEW,
        }
    path = Path(diagnostics_report_path)
    if not path.exists():
        return {
            "mechanism_id": mechanism_id,
            "mechanism_review_status": "missing",
            "diagnostics_status": "missing",
            "allowed": False,
            "reason": BLOCKED_NO_MECHANISM_REVIEW,
        }
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {
            "mechanism_id": mechanism_id,
            "mechanism_review_status": "invalid_report",
            "diagnostics_status": "invalid_report",
            "allowed": False,
            "reason": BLOCKED_NO_MECHANISM_REVIEW,
        }
    ok, reason = validate_report_contract(report, "mechanism_diagnostics_v1", timeframe="1h")
    if not ok:
        return {
            "mechanism_id": mechanism_id,
            "mechanism_review_status": "invalid_report",
            "diagnostics_status": "invalid_report",
            "allowed": False,
            "reason": reason,
        }
    expected_hash = (mechanism_hashes or {}).get(mechanism_id)
    blueprint_hash = blueprint.get("mechanism_sha256")
    if expected_hash and blueprint_hash != expected_hash:
        return {
            "mechanism_id": mechanism_id,
            "mechanism_review_status": "hash_mismatch",
            "diagnostics_status": "hash_mismatch",
            "allowed": False,
            "reason": "BLUEPRINT_MECHANISM_SHA256_MISMATCH",
            "expected_mechanism_sha256": expected_hash,
            "blueprint_mechanism_sha256": blueprint_hash,
        }
    for row in report.get("diagnostics", []):
        if str(row.get("mechanism_id")) == mechanism_id:
            action = str(row.get("next_action", ""))
            diagnostics_hash = row.get("mechanism_sha256")
            if expected_hash and diagnostics_hash != expected_hash:
                return {
                    "mechanism_id": mechanism_id,
                    "mechanism_review_status": "hash_mismatch",
                    "diagnostics_status": "hash_mismatch",
                    "allowed": False,
                    "reason": "STALE_MECHANISM_DIAGNOSTICS_HASH_MISMATCH",
                    "expected_mechanism_sha256": expected_hash,
                    "diagnostics_mechanism_sha256": diagnostics_hash,
                }
            return {
                "mechanism_id": mechanism_id,
                "mechanism_review_status": action,
                "diagnostics_status": action,
                "mechanism_sha256": diagnostics_hash,
                "allowed": action in ALLOWED_MECHANISM_ACTIONS,
                "reason": "MECHANISM_GATE_PASSED"
                if action in ALLOWED_MECHANISM_ACTIONS
                else "MECHANISM_NOT_BLUEPRINT_READY",
            }
    return {
        "mechanism_id": mechanism_id,
        "mechanism_review_status": "missing",
        "diagnostics_status": "missing",
        "allowed": False,
        "reason": BLOCKED_NO_MECHANISM_REVIEW,
    }


def evaluate_blueprint(
    blueprint: dict[str, Any],
    *,
    metrics_dir: str | Path | None = None,
    diagnostics_report_path: str | Path | None = DEFAULT_DIAGNOSTICS_REPORT,
    mechanism_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    validation = validate_blueprint(blueprint)
    metrics_source = "not_applicable"
    lineage = load_mechanism_lineage(blueprint, diagnostics_report_path, mechanism_hashes)
    if not validation.complete:
        gate_result = {
            "decision": "BLOCKED",
            "reason": validation.reason,
            "failed_gates": list(validation.missing_fields),
            "gate_set": STANDARD_VALIDATION_GATES["gate_set"],
        }
    elif not lineage["allowed"]:
        gate_result = {
            "decision": "BLOCKED",
            "reason": lineage["reason"],
            "failed_gates": ["mechanism_review"],
            "gate_set": STANDARD_VALIDATION_GATES["gate_set"],
        }
        metrics_source = "blocked_by_mechanism"
    else:
        validation_metrics = load_validation_metrics(str(blueprint.get("id", "")), metrics_dir, blueprint)
        metrics_source = "validation_report" if validation_metrics is not None else "missing"
        gate_set = (
            blueprint.get("validation_gates", {}).get("gate_set")
            if isinstance(blueprint.get("validation_gates"), dict)
            else None
        )
        gate_result = evaluate_validation_gates(validation_metrics, gate_set)

    return {
        "id": blueprint.get("id"),
        "name": blueprint.get("name", blueprint.get("id")),
        "source_path": blueprint.get("_source_path"),
        "timeframe": blueprint.get("timeframe", "1h"),
        "blueprint_validation": validation.to_dict(),
        "gate_result": gate_result,
        "decision": gate_result["decision"],
        "reason": gate_result["reason"],
        "validation_metrics_source": metrics_source,
        "mechanism_id": lineage.get("mechanism_id"),
        "mechanism_review_status": lineage.get("mechanism_review_status"),
        "diagnostics_status": lineage.get("diagnostics_status"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
    }


def build_report(
    symbol: str = "SOL",
    blueprint_dir: str | Path = DEFAULT_BLUEPRINT_DIR,
    metrics_dir: str | Path | None = None,
    diagnostics_report_path: str | Path | None = DEFAULT_DIAGNOSTICS_REPORT,
    mechanism_dir: str | Path = DEFAULT_MECHANISM_DIR,
) -> dict[str, Any]:
    blueprints = load_blueprints(blueprint_dir)
    mechanism_hashes = active_mechanism_hashes(load_mechanisms(mechanism_dir))
    evaluations = [
        evaluate_blueprint(
            blueprint,
            metrics_dir=metrics_dir,
            diagnostics_report_path=diagnostics_report_path,
            mechanism_hashes=mechanism_hashes,
        )
        for blueprint in blueprints
    ]
    decision_counts: dict[str, int] = {}
    for row in evaluations:
        decision = str(row["decision"])
        decision_counts[decision] = decision_counts.get(decision, 0) + 1

    return {
        "schema_version": "strategy_workbench_1h_v1",
        "report": "SOL_STRATEGY_WORKBENCH_1H_V1",
        "generated_at_utc": utc_run_id("strategy_workbench_1h", symbol, "1h"),
        "symbol": symbol.upper(),
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "optimizer_scope": False,
        "blueprint_dir": str(blueprint_dir),
        "mechanism_dir": str(mechanism_dir),
        "metrics_dir": str(metrics_dir) if metrics_dir else None,
        "diagnostics_report_path": str(diagnostics_report_path) if diagnostics_report_path else None,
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
    parser = argparse.ArgumentParser(description="Run research-only 1h strategy workbench")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--blueprint-dir", default=str(DEFAULT_BLUEPRINT_DIR))
    parser.add_argument("--mechanism-dir", default=str(DEFAULT_MECHANISM_DIR))
    parser.add_argument("--metrics-dir", default="")
    parser.add_argument("--diagnostics-report", default=str(DEFAULT_DIAGNOSTICS_REPORT))
    parser.add_argument("--save", default="analysis/reports/strategy_workbench_1h_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(
        args.symbol,
        args.blueprint_dir,
        args.metrics_dir or None,
        args.diagnostics_report or None,
        args.mechanism_dir,
    )
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("strategy_workbench_1h", args.symbol, "1h"),
            run_type="strategy_workbench_1h",
            symbol=args.symbol,
            timeframe="1h",
            data_dir=Path("data/historical"),
            script="analysis/strategy_factory/workbench_1h.py",
            params={
                "blueprint_dir": args.blueprint_dir,
                "mechanism_dir": args.mechanism_dir,
                "metrics_dir": args.metrics_dir or None,
                "diagnostics_report": args.diagnostics_report or None,
                "research_only": True,
            },
            result=summarize_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
