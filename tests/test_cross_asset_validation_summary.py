# -*- coding: utf-8 -*-

import json
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.cross_asset_validation_summary import (  # noqa: E402
    build_report,
    classify_cross_asset,
    load_validation_report,
    summarize_validation_report,
    validation_report_path,
)


BLUEPRINT = "premium_breakout_acceptance_downtrend_short_followthrough_1bar"


def _report(symbol: str, decision: str = "RESEARCH_MORE", holdout: float = 1.0, stress: float = 1.0) -> dict:
    return {
        "schema_version": "strategy_blueprint_validation_v1",
        "report": "test",
        "symbol": symbol,
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint": {"id": BLUEPRINT, "mechanism_id": "premium_breakout_acceptance"},
        "execution": {
            "status": "EVALUATED",
            "signal_count": 99,
            "gate_result": {
                "decision": decision,
                "reason": "INSUFFICIENT_SAMPLE_ONLY" if decision == "RESEARCH_MORE" else "FAILED",
                "failed_gates": ["min_closed_trades"] if decision == "RESEARCH_MORE" else ["holdout_positive"],
            },
            "validation_metrics": {
                "closed_trades": 67,
                "profit_factor": 1.42,
                "total_pnl_pct": 36.0,
                "recent_120d_pnl_pct": 8.0,
                "holdout_pnl_pct": holdout,
                "stress_pnl_pct": stress,
                "max_drawdown_pct": 25.0,
                "shifted_random_control_lift": True,
                "walk_forward_pass": True,
                "monte_carlo_pass": True,
                "scenario_stress_pass": True,
            },
        },
    }


def test_validation_report_path_uses_sol_without_prefix():
    assert validation_report_path("SOL", BLUEPRINT).name == f"{BLUEPRINT}_validation_report.json"
    assert validation_report_path("BTC", BLUEPRINT).name == f"BTC_{BLUEPRINT}_validation_report.json"


def test_load_validation_report_checks_contract_and_blueprint():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp) / f"{BLUEPRINT}_validation_report.json"
        path.write_text(json.dumps(_report("SOL")), encoding="utf-8")

        loaded = load_validation_report(path, "SOL", BLUEPRINT)

    assert loaded is not None
    assert loaded["symbol"] == "SOL"


def test_summarize_missing_report_is_safe():
    row = summarize_validation_report(None, "SOL", BLUEPRINT)

    assert row["status"] == "MISSING"
    assert row["decision"] == "MISSING_REPORT"


def test_classify_sol_specific_research_more_when_others_fail():
    rows = [
        summarize_validation_report(_report("SOL"), "SOL", BLUEPRINT),
        summarize_validation_report(_report("BTC", decision="KILL", holdout=-1.0, stress=-1.0), "BTC", BLUEPRINT),
        summarize_validation_report(_report("ETH", decision="KILL", holdout=-1.0, stress=-1.0), "ETH", BLUEPRINT),
    ]

    result = classify_cross_asset(rows)

    assert result["decision"] == "SOL_SPECIFIC_RESEARCH_MORE"
    assert result["research_more_assets"] == ["SOL"]


def test_build_report_reads_expected_symbol_files():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        report_dir = Path(tmp)
        validation_report_path("SOL", BLUEPRINT, report_dir).write_text(json.dumps(_report("SOL")), encoding="utf-8")
        validation_report_path("BTC", BLUEPRINT, report_dir).write_text(
            json.dumps(_report("BTC", decision="KILL", holdout=-1.0, stress=-1.0)),
            encoding="utf-8",
        )

        report = build_report(BLUEPRINT, ("SOL", "BTC"), report_dir)

    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["classification"]["decision"] == "SOL_SPECIFIC_RESEARCH_MORE"
