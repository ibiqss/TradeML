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
        "validation_gates": {"gate_set": "standard_15m_v1"},
    }


def test_incomplete_blueprint_blocks_backtest():
    result = validate_blueprint({"market_mechanism": "x"})

    assert not result.complete
    assert result.status == "BLOCKED"
    assert result.reason == BLOCKED_INCOMPLETE
    assert "setup" in result.missing_fields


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

    assert {item["id"] for item in loaded} == {
        "btc_sol_lag_reaction",
        "session_range_reversion_limit",
        "volatility_compression_expansion",
    }
    assert all(validate_blueprint(item).complete for item in loaded)
