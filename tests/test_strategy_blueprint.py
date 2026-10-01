# -*- coding: utf-8 -*-

import json
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.blueprint import (  # noqa: E402
    BLOCKED_INCOMPLETE,
    evaluate_validation_gates,
    load_blueprints,
    validate_blueprint,
)


def _complete_blueprint() -> dict:
    return {
        "market_mechanism": "mechanism",
        "setup": {"context": "setup"},
        "trigger": {"type": "trigger"},
        "confirmation": {"required": ["flow"]},
        "invalidation": {"conditions": ["invalid"]},
        "exit_model": {"type": "exit"},
        "risk_model": {"risk": "small"},
        "validation_gates": {"gate_set": "standard_1h_v1"},
    }


def test_incomplete_blueprint_blocks_backtest():
    result = validate_blueprint({"market_mechanism": "x"})

    assert not result.complete
    assert result.status == "BLOCKED"
    assert result.reason == BLOCKED_INCOMPLETE
    assert "setup" in result.missing_fields


def test_locked_payoff_gate_set_uses_contract_evidence_not_trade_pf():
    result = evaluate_validation_gates(
        {
            "completed_contracts": 10,
            "traded_contracts": 8,
            "all_stress_trades_positive": True,
            "every_available_year_nonnegative": True,
            "adverse_convergence_within_buffer": True,
            "next_bar_execution": True,
            "stress_max_drawdown_pct": 0.0,
        },
        "locked_payoff_arbitrage_v1",
    )

    assert result["decision"] == "RESEARCH_MORE"
    assert result["failed_gates"] == []


def test_recent_regime_alpha_gate_requires_two_quarters_and_controls():
    result = evaluate_validation_gates(
        {
            "non_overlapping_events": 19,
            "stress_return_pct": 5.8,
            "q1_stress_return_pct": 1.0,
            "q2_stress_return_pct": 4.8,
            "execution_controls_pass": True,
            "max_drawdown_pct": 9.7,
        },
        "recent_regime_alpha_2026_v1",
    )

    assert result["decision"] == "RESEARCH_MORE"
    assert result["failed_gates"] == []


def test_complete_blueprint_validates():
    result = validate_blueprint(_complete_blueprint())

    assert result.complete
    assert result.status == "COMPLETE"
    assert result.missing_fields == ()


def test_validation_gates_pass_research_only_when_all_metrics_pass():
    result = evaluate_validation_gates(
        {
            "closed_trades": 100,
            "profit_factor": 1.25,
            "recent_120d_pnl_pct": 1.0,
            "holdout_pnl_pct": 1.0,
            "stress_pnl_pct": 1.0,
            "shifted_random_control_lift": True,
            "backtest_ledger_audit_pass": True,
            "stress_backtest_ledger_audit_pass": True,
            "walk_forward_pass": True,
            "monte_carlo_pass": True,
            "scenario_stress_pass": True,
            "max_drawdown_pct": 20.0,
        }
    )

    assert result["decision"] == "RESEARCH_MORE"
    assert result["reason"] == "PASSED_RESEARCH_GATES_NO_PROMOTION"
    assert result["failed_gates"] == []


def test_validation_gates_kill_failed_metrics():
    result = evaluate_validation_gates(
        {
            "closed_trades": 100,
            "profit_factor": 0.8,
            "recent_120d_pnl_pct": -1.0,
            "holdout_pnl_pct": -1.0,
            "stress_pnl_pct": -1.0,
            "shifted_random_control_lift": False,
            "max_drawdown_pct": 50.0,
        }
    )

    assert result["decision"] == "KILL"
    assert "min_profit_factor" in result["failed_gates"]
    assert "shifted_random_control_lift" in result["failed_gates"]


def test_validation_gates_fail_closed_on_nan_and_string_booleans():
    result = evaluate_validation_gates(
        {
            "closed_trades": 100,
            "profit_factor": float("nan"),
            "recent_120d_pnl_pct": float("nan"),
            "holdout_pnl_pct": 1.0,
            "stress_pnl_pct": 1.0,
            "shifted_random_control_lift": "false",
            "backtest_ledger_audit_pass": "true",
            "stress_backtest_ledger_audit_pass": True,
            "walk_forward_pass": True,
            "monte_carlo_pass": True,
            "scenario_stress_pass": True,
            "max_drawdown_pct": float("nan"),
        }
    )

    assert result["decision"] == "KILL"
    assert "min_profit_factor" in result["failed_gates"]
    assert "recent_120d_positive" in result["failed_gates"]
    assert "shifted_random_control_lift" in result["failed_gates"]
    assert "backtest_ledger_audit_pass" in result["failed_gates"]
    assert "max_drawdown_pct" in result["failed_gates"]


def test_validation_gates_reject_boolean_economic_metrics():
    result = evaluate_validation_gates(
        {
            "closed_trades": 100,
            "profit_factor": 1.25,
            "recent_120d_pnl_pct": True,
            "holdout_pnl_pct": True,
            "stress_pnl_pct": True,
            "shifted_random_control_lift": True,
            "backtest_ledger_audit_pass": True,
            "stress_backtest_ledger_audit_pass": True,
            "walk_forward_pass": True,
            "monte_carlo_pass": True,
            "scenario_stress_pass": True,
            "max_drawdown_pct": False,
        }
    )

    assert result["decision"] == "KILL"
    assert {"recent_120d_positive", "holdout_positive", "stress_positive", "max_drawdown_pct"}.issubset(
        result["failed_gates"]
    )


def test_special_gate_drawdown_maximum_is_inclusive():
    locked = evaluate_validation_gates(
        {
            "completed_contracts": 8,
            "traded_contracts": 6,
            "all_stress_trades_positive": True,
            "every_available_year_nonnegative": True,
            "adverse_convergence_within_buffer": True,
            "next_bar_execution": True,
            "stress_max_drawdown_pct": 1.0,
        },
        "locked_payoff_arbitrage_v1",
    )
    recent = evaluate_validation_gates(
        {
            "non_overlapping_events": 15,
            "stress_return_pct": 1.0,
            "q1_stress_return_pct": 1.0,
            "q2_stress_return_pct": 1.0,
            "execution_controls_pass": True,
            "max_drawdown_pct": 15.0,
        },
        "recent_regime_alpha_2026_v1",
    )

    assert locked["failed_gates"] == []
    assert recent["failed_gates"] == []


def test_ideas_folder_is_not_loaded_as_blueprints():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp_path = Path(tmp)
        blueprint_dir = tmp_path / "blueprints"
        ideas_dir = tmp_path / "ideas"
        blueprint_dir.mkdir()
        ideas_dir.mkdir()
        (blueprint_dir / "real.json").write_text(json.dumps(_complete_blueprint()), encoding="utf-8")
        (ideas_dir / "idea.json").write_text(json.dumps({"market_mechanism": "raw idea"}), encoding="utf-8")

        loaded = load_blueprints(blueprint_dir)

    assert len(loaded) == 1
    assert loaded[0]["id"] == "real"


def test_default_blueprints_are_complete():
    blueprint_dir = ROOT / "analysis" / "strategy_factory" / "blueprints"
    loaded = load_blueprints(blueprint_dir)

    # The catalog is intentionally allowed to evolve as research proposals
    # are archived or replaced.  Pin the deployment references here instead
    # of freezing an obsolete historical filename list into the test.
    required_references = {
        "long_69k_parent_core_v1",
        "short_sideways_feature_guard_v2",
        "short_transition_targeted_causal_ranker_v2",
    }
    loaded_ids = {item["id"] for item in loaded}
    assert required_references <= loaded_ids
    assert all(validate_blueprint(item).complete for item in loaded)
