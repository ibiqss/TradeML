# -*- coding: utf-8 -*-

import json
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.edge_incubation_cycle import (  # noqa: E402
    run_incubation_cycle,
    run_validation_reports,
    validation_output_path,
)
from analysis.strategy_factory.edge_incubation_monitor import DEFAULT_BLUEPRINT  # noqa: E402


def _validation_builder(**kwargs):
    symbol = kwargs["symbol"]
    return {
        "schema_version": "strategy_blueprint_validation_v1",
        "report": "test",
        "symbol": symbol.upper(),
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint": {"id": kwargs["blueprint_id"], "mechanism_id": "premium_breakout_acceptance"},
        "execution": {
            "status": "EVALUATED",
            "signal_count": 99,
            "gate_result": {
                "decision": "RESEARCH_MORE",
                "reason": "INSUFFICIENT_SAMPLE_ONLY",
                "failed_gates": ["min_closed_trades"],
            },
            "validation_metrics": {
                "closed_trades": 67,
                "profit_factor": 1.42,
            },
        },
    }


def _cross_asset_builder(blueprint_id, symbols, report_dir):
    return {
        "schema_version": "cross_asset_validation_summary_v1",
        "report": "test",
        "timeframe": "1h",
        "blueprint_id": blueprint_id,
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "rows": [{"symbol": symbol.upper()} for symbol in symbols],
        "classification": {
            "decision": "SOL_SPECIFIC_RESEARCH_MORE",
            "reason": "test",
            "cross_asset_confirming_assets": [],
        },
    }


def _monitor_builder(symbol, blueprint_id, report_dir, cross_asset_path):
    return {
        "schema_version": "edge_incubation_monitor_v1",
        "report": "test",
        "symbol": symbol.upper(),
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint_id": blueprint_id,
        "incubation_state": {
            "state": "INCUBATING_INSUFFICIENT_SAMPLE",
            "action": "FREEZE_AND_ACCUMULATE_MORE_EVIDENCE",
            "reason": "test",
            "strict_rules": [
                "no_live_config",
                "no_approved_strategy",
                "no_strategy_candidate_file",
            ],
        },
    }


def test_validation_output_path_prefixes_non_sol_assets():
    assert validation_output_path("SOL", DEFAULT_BLUEPRINT).name == f"{DEFAULT_BLUEPRINT}_validation_report.json"
    assert validation_output_path("BTC", DEFAULT_BLUEPRINT).name == f"BTC_{DEFAULT_BLUEPRINT}_validation_report.json"


def test_run_validation_reports_writes_symbol_reports():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        rows = run_validation_reports(
            blueprint_id=DEFAULT_BLUEPRINT,
            symbols=("SOL", "BTC"),
            report_dir=tmp,
            validation_builder=_validation_builder,
        )

        sol_path = validation_output_path("SOL", DEFAULT_BLUEPRINT, tmp)
        btc_path = validation_output_path("BTC", DEFAULT_BLUEPRINT, tmp)
        sol_exists = sol_path.exists()
        btc_exists = btc_path.exists()

    assert rows[0]["status"] == "GENERATED"
    assert rows[1]["status"] == "GENERATED"
    assert sol_exists
    assert btc_exists


def test_run_validation_reports_can_reuse_existing_reports():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = validation_output_path("SOL", DEFAULT_BLUEPRINT, tmp)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")

        rows = run_validation_reports(
            blueprint_id=DEFAULT_BLUEPRINT,
            symbols=("SOL",),
            report_dir=tmp,
            reuse_existing_validation=True,
            validation_builder=_validation_builder,
        )

    assert rows == [{"symbol": "SOL", "status": "REUSED", "path": str(path)}]


def test_run_incubation_cycle_writes_cross_asset_monitor_and_cycle_reports():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        report = run_incubation_cycle(
            symbol="SOL",
            blueprint_id=DEFAULT_BLUEPRINT,
            symbols=("SOL", "BTC"),
            report_dir=tmp,
            validation_builder=_validation_builder,
            cross_asset_builder=_cross_asset_builder,
            monitor_builder=_monitor_builder,
        )
        report_dir = Path(tmp)

        cross_path = report_dir / "cross_asset_premium_breakout_validation_summary.json"
        monitor_path = report_dir / "edge_incubation_monitor_report.json"
        cross_exists = cross_path.exists()
        monitor_exists = monitor_path.exists()

    assert report["schema_version"] == "edge_incubation_cycle_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["cycle_status"]["state"] == "INCUBATING_INSUFFICIENT_SAMPLE"
    assert "no_strategy_candidate_file" in report["cycle_status"]["strict_rules"]
    assert cross_exists
    assert monitor_exists


def test_cycle_outputs_are_valid_json_files():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        run_incubation_cycle(
            blueprint_id=DEFAULT_BLUEPRINT,
            symbols=("SOL",),
            report_dir=tmp,
            validation_builder=_validation_builder,
            cross_asset_builder=_cross_asset_builder,
            monitor_builder=_monitor_builder,
        )
        monitor_path = Path(tmp) / "edge_incubation_monitor_report.json"

        payload = json.loads(monitor_path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == "edge_incubation_monitor_v1"

