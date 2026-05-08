# -*- coding: utf-8 -*-

import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.playbook_synthesis_lab import build_report, load_research_inputs, synthesize_playbooks  # noqa: E402


def _range_report():
    return {
        "report": "SOL_FEATURE_RANGE_DISCOVERY_V1",
        "triggers": [
            {
                "trigger": "breakout_structure_retest",
                "suggested_filters": [
                    {"filter": "SHORT side + close_location_pct in [0.0, 0.2454]", "feature": "close_location_pct", "side": "SHORT", "range": "a", "profit_factor": 3.982, "pnl": 1053.9, "trades": 79},
                    {"filter": "SHORT side + delta_ratio in [-0.3054, -0.1382]", "feature": "delta_ratio", "side": "SHORT", "range": "b", "profit_factor": 3.29, "pnl": 966.8, "trades": 79},
                ],
                "suggested_vetoes": [
                    {"veto": "SHORT side + close_location_pct in [0.8667, 1.0]", "feature": "close_location_pct", "side": "SHORT", "range": "c", "profit_factor": 0.14, "pnl": -2000, "trades": 79}
                ],
            },
            {
                "trigger": "trend_pullback_reaction",
                "suggested_filters": [
                    {"filter": "SHORT side + close_location_pct in [0.0, 0.1922]", "feature": "close_location_pct", "side": "SHORT", "range": "d", "profit_factor": 1.95, "pnl": 1117.1, "trades": 56}
                ],
                "suggested_vetoes": [
                    {"veto": "LONG side + range_expansion_ratio in [0.6987, 0.8521]", "feature": "range_expansion_ratio", "side": "LONG", "range": "e", "profit_factor": 0.34, "pnl": -1231, "trades": 50}
                ],
            },
            {
                "trigger": "vwap_reclaim_reject",
                "suggested_filters": [
                    {"filter": "LONG side + vwap_z_96 in [0.5443, 2.6779]", "feature": "vwap_z_96", "side": "LONG", "range": "f", "profit_factor": 2.8, "pnl": 776, "trades": 31}
                ],
                "suggested_vetoes": [
                    {"veto": "LONG side + sol_vs_btc_rs_96 in [-0.0432, -0.0147]", "feature": "sol_vs_btc_rs_96", "side": "LONG", "range": "g", "profit_factor": 0.3, "pnl": -675, "trades": 25}
                ],
            },
            {
                "trigger": "liquidity_sweep_reversal",
                "suggested_filters": [
                    {"filter": "LONG side + delta_ratio in [0.1168, 0.3546]", "feature": "delta_ratio", "side": "LONG", "range": "h", "profit_factor": 8.5, "pnl": 491, "trades": 25}
                ],
                "suggested_vetoes": [
                    {"veto": "LONG side + sol_vs_btc_rs_96 in [-0.0355, -0.0119]", "feature": "sol_vs_btc_rs_96", "side": "LONG", "range": "i", "profit_factor": 0.08, "pnl": -574, "trades": 20}
                ],
            },
            {
                "trigger": "fvg_retest_reaction",
                "suggested_filters": [],
                "suggested_vetoes": [
                    {"veto": "LONG side + buy_absorption_score in [0.0, 0.0022]", "feature": "buy_absorption_score", "side": "LONG", "range": "j", "profit_factor": 0.32, "pnl": -614, "trades": 26}
                ],
            },
        ],
    }


def _failure_report():
    return {
        "report": "SOL_FAILURE_SCORECARD_V1",
        "scorecards": [
            {"name": "breakout_structure_retest", "failure_tags": ["NO_EDGE", "OVERTRADING", "RISK_DAMAGE", "COST_FRAGILE"], "action_priority": "P1_FIX_BEFORE_RETEST"},
            {"name": "trend_pullback_reaction", "failure_tags": ["NO_EDGE", "OVERTRADING", "RISK_DAMAGE", "COST_FRAGILE"], "action_priority": "P1_FIX_BEFORE_RETEST"},
            {"name": "vwap_reclaim_reject", "failure_tags": ["NO_EDGE", "COST_FRAGILE"], "action_priority": "P2_RESEARCH_REFINEMENT"},
            {"name": "liquidity_sweep_reversal", "failure_tags": ["NO_EDGE", "COST_FRAGILE"], "action_priority": "P2_RESEARCH_REFINEMENT"},
            {"name": "fvg_retest_reaction", "failure_tags": ["NO_EDGE", "COST_FRAGILE"], "action_priority": "P2_RESEARCH_REFINEMENT"},
        ],
    }


def _inputs():
    return {"task": {"report": "SOL_TASK_INDICATOR_LAB_V1"}, "range": _range_report(), "failure": _failure_report(), "flow_confirmation": None, "paths": {}}


def _playbook(result, name):
    return next(item for item in result["playbooks"] if item["name"] == name)


def test_load_research_inputs_tolerates_missing_optional_reports(tmp_path):
    task = tmp_path / "task.json"
    task.write_text(json.dumps({"report": "TASK"}), encoding="utf-8")

    inputs = load_research_inputs(task_report_path=task, range_report_path=tmp_path / "missing-range.json", failure_report_path=tmp_path / "missing-failure.json", flow_confirmation_report_path=tmp_path / "missing-flow.json")

    assert inputs["task"]["report"] == "TASK"
    assert inputs["range"] is None
    assert inputs["failure"] is None
    assert inputs["flow_confirmation"] is None


def test_short_continuation_is_validation_ready_with_expected_rules():
    result = synthesize_playbooks(_inputs())
    playbook = _playbook(result, "short_continuation_breakdown")

    assert playbook["status"] == "VALIDATION_READY"
    assert playbook["direction"] == "SHORT"
    assert playbook["source_triggers"] == ["breakout_structure_retest", "trend_pullback_reaction"]
    assert any(row["feature"] == "close_location_pct" for row in playbook["range_filters"])
    assert any(row["feature"] == "delta_ratio" for row in playbook["range_filters"])
    assert len(playbook["validation_rules"]) >= 3
    assert playbook["validation_priority"] == "P1_VALIDATE_FIRST"


def test_watchlist_and_rejected_seed_statuses():
    result = synthesize_playbooks(_inputs())

    assert _playbook(result, "vwap_reclaim_momentum")["status"] == "WATCHLIST_ONLY"
    assert _playbook(result, "liquidity_sweep_reversal_contextual")["status"] == "WATCHLIST_ONLY"
    assert _playbook(result, "fvg_retest_reaction")["status"] == "REJECTED_SEED"


def test_liquidity_seed_carries_relative_strength_veto():
    result = synthesize_playbooks(_inputs())
    playbook = _playbook(result, "liquidity_sweep_reversal_contextual")

    assert any(row["feature"] == "sol_vs_btc_rs_96" for row in playbook["vetoes"])
    assert any("SOL/BTC" in item for item in playbook["external_sentinel"])


def test_report_is_research_only_and_deterministic(tmp_path):
    task = tmp_path / "task.json"
    ranges = tmp_path / "ranges.json"
    failure = tmp_path / "failure.json"
    task.write_text(json.dumps({"report": "SOL_TASK_INDICATOR_LAB_V1"}), encoding="utf-8")
    ranges.write_text(json.dumps(_range_report()), encoding="utf-8")
    failure.write_text(json.dumps(_failure_report()), encoding="utf-8")

    report = build_report("SOL", task_report_path=task, range_report_path=ranges, failure_report_path=failure, flow_confirmation_report_path=tmp_path / "missing-flow.json")

    assert report["schema_version"] == "playbook_synthesis_lab_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["ranking"][0] == "short_continuation_breakdown"
    assert set(report["status_counts"]) == {"REJECTED_SEED", "VALIDATION_READY", "WATCHLIST_ONLY"}
    for playbook in report["playbooks"]:
        assert "strategy_candidate" not in playbook
        assert "approved" not in playbook
        assert "active" not in playbook


def test_missing_range_and_failure_reports_fall_back_safely():
    result = synthesize_playbooks({"task": None, "range": None, "failure": None, "flow_confirmation": None, "paths": {}})

    assert _playbook(result, "short_continuation_breakdown")["status"] == "WATCHLIST_ONLY"
    assert _playbook(result, "vwap_reclaim_momentum")["status"] == "REJECTED_SEED"
    assert _playbook(result, "fvg_retest_reaction")["status"] == "REJECTED_SEED"
