# -*- coding: utf-8 -*-

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.edge_incubation_monitor import (  # noqa: E402
    DEFAULT_BLUEPRINT,
    build_report,
    evaluate_incubation_state,
    load_candidate_validation,
    load_cross_asset_summary,
    validation_report_path,
)


def _validation_report(
    *,
    decision: str = "RESEARCH_MORE",
    failed_gates: list[str] | None = None,
    closed_trades: int = 67,
    profit_factor: float = 1.42,
    holdout: float = 10.0,
    stress: float = 15.0,
) -> dict:
    return {
        "schema_version": "strategy_blueprint_validation_v1",
        "report": "test",
        "symbol": "SOL",
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint": {
            "id": DEFAULT_BLUEPRINT,
            "mechanism_id": "premium_breakout_acceptance",
            "mechanism_sha256": "abc",
        },
        "execution": {
            "status": "EVALUATED",
            "signal_count": 99,
            "gate_result": {
                "decision": decision,
                "reason": "INSUFFICIENT_SAMPLE_ONLY",
                "failed_gates": failed_gates if failed_gates is not None else ["min_closed_trades"],
            },
            "validation_metrics": {
                "closed_trades": closed_trades,
                "filled_trades": closed_trades,
                "profit_factor": profit_factor,
                "total_pnl_pct": 36.0,
                "recent_120d_pnl_pct": 8.0,
                "holdout_pnl_pct": holdout,
                "stress_pnl_pct": stress,
                "max_drawdown_pct": 25.0,
                "shifted_random_control_lift": True,
                "backtest_ledger_audit_pass": True,
                "stress_backtest_ledger_audit_pass": True,
                "walk_forward_pass": True,
                "monte_carlo_pass": True,
                "scenario_stress_pass": True,
            },
        },
    }


def _cross_asset(decision: str = "SOL_SPECIFIC_RESEARCH_MORE") -> dict:
    return {
        "schema_version": "cross_asset_validation_summary_v1",
        "report": "test",
        "timeframe": "1h",
        "blueprint_id": DEFAULT_BLUEPRINT,
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "classification": {
            "decision": decision,
            "reason": "test",
            "cross_asset_confirming_assets": [],
        },
    }


def _data_evidence(days: int = 90) -> dict:
    start = pd.Timestamp("2024-01-01")
    end = start + pd.Timedelta(days=days)
    return {"start": str(start), "end": str(end), "rows": int(days * 24)}


def _write_historical(data_dir: Path, rows: int = 260) -> None:
    idx = pd.date_range("2026-01-01", periods=rows, freq="1h")
    frame = pd.DataFrame(
        {
            "timestamp": idx,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "volume": 1000.0,
            "quote_volume": 100500.0,
            "num_trades": 100,
            "taker_buy_volume": 520.0,
            "taker_buy_quote_volume": 52260.0,
        }
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(data_dir / "SOLUSDT_1h.parquet", index=False)


def test_load_candidate_validation_checks_contract_and_blueprint():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = validation_report_path("SOL", DEFAULT_BLUEPRINT, tmp)
        path.write_text(json.dumps(_validation_report()), encoding="utf-8")

        report = load_candidate_validation("SOL", DEFAULT_BLUEPRINT, tmp)

    assert report is not None
    assert report["blueprint"]["id"] == DEFAULT_BLUEPRINT


def test_load_cross_asset_summary_rejects_wrong_blueprint():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp) / "cross.json"
        payload = _cross_asset()
        payload["blueprint_id"] = "wrong"
        path.write_text(json.dumps(payload), encoding="utf-8")

        report = load_cross_asset_summary(path, DEFAULT_BLUEPRINT)

    assert report is None


def test_incubation_too_sparse_when_cadence_is_not_active_enough():
    result = evaluate_incubation_state(_validation_report(), _cross_asset(), _data_evidence(days=900))

    assert result["state"] == "INCUBATING_TOO_SPARSE_FOR_ACTIVE_1H"
    assert result["activity"]["closed_trades_per_30d"] < result["activity"]["min_active_trades_per_30d"]
    assert result["sample"]["closed_trades"] == 67


def test_incubation_insufficient_sample_when_only_sample_gate_fails_but_cadence_is_active():
    result = evaluate_incubation_state(_validation_report(), _cross_asset(), _data_evidence(days=90))

    assert result["state"] == "INCUBATING_INSUFFICIENT_SAMPLE"
    assert result["sample"]["closed_trades"] == 67
    assert result["sample"]["remaining_to_minimum"] == 13
    assert result["failed_checks"] == []
    assert "no_strategy_candidate_file" in result["strict_rules"]


def test_ready_for_next_gate_when_sample_and_checks_pass():
    report = _validation_report(failed_gates=[], closed_trades=82)

    result = evaluate_incubation_state(report, _cross_asset("CROSS_ASSET_CONFIRMED_RESEARCH_MORE"), _data_evidence(days=90))

    assert result["state"] == "READY_FOR_NEXT_VALIDATION_GATE"
    assert result["sample"]["remaining_to_minimum"] == 0


def test_kill_incubation_when_holdout_or_stress_fails():
    report = _validation_report(
        decision="KILL",
        failed_gates=["holdout_positive", "stress_positive"],
        closed_trades=90,
        holdout=-1.0,
        stress=-2.0,
    )

    result = evaluate_incubation_state(report, _cross_asset())

    assert result["state"] == "KILL_INCUBATION"
    assert "holdout_positive" in result["failed_checks"]
    assert "stress_positive" in result["failed_checks"]


def test_missing_validation_report_is_safe():
    result = evaluate_incubation_state(None, _cross_asset())

    assert result["state"] == "MISSING_EVIDENCE"
    assert result["action"] == "RUN_VALIDATION_FIRST"


def test_build_report_is_research_only_and_uses_report_files():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        report_dir = Path(tmp)
        data_dir = report_dir / "historical"
        _write_historical(data_dir)
        validation_report_path("SOL", DEFAULT_BLUEPRINT, report_dir).write_text(
            json.dumps(_validation_report()),
            encoding="utf-8",
        )
        cross_path = report_dir / "cross.json"
        cross_path.write_text(json.dumps(_cross_asset()), encoding="utf-8")

        report = build_report("SOL", DEFAULT_BLUEPRINT, report_dir, cross_path, data_dir)

    assert report["schema_version"] == "edge_incubation_monitor_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["incubation_state"]["state"] == "INCUBATING_INSUFFICIENT_SAMPLE"
