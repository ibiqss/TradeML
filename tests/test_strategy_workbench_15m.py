# -*- coding: utf-8 -*-

import json
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.workbench_15m import build_report, evaluate_blueprint  # noqa: E402


def _complete_blueprint(metrics=None) -> dict:
    data = {
        "id": "test_blueprint",
        "name": "Test Blueprint",
        "market_mechanism": "mechanism",
        "setup": {"context": "setup"},
        "trigger": {"type": "trigger"},
        "confirmation": {"required": ["flow"]},
        "invalidation": {"conditions": ["invalid"]},
        "exit_model": {"type": "exit"},
        "risk_model": {"risk": "small"},
        "validation_gates": {"gate_set": "standard_15m_v1"},
    }
    if metrics is not None:
        data["validation_metrics"] = metrics
    return data


def test_workbench_blocks_incomplete_blueprint():
    result = evaluate_blueprint({"id": "bad", "market_mechanism": "x"})

    assert result["decision"] == "BLOCKED"
    assert result["reason"] == "BACKTEST_BLOCKED_INCOMPLETE_BLUEPRINT"
    assert not result["strategy_candidate_generation"]


def test_workbench_blocks_complete_blueprint_without_metrics():
    result = evaluate_blueprint(_complete_blueprint())

    assert result["blueprint_validation"]["complete"]
    assert result["decision"] == "BLOCKED"
    assert result["reason"] == "BACKTEST_BLOCKED_NO_VALIDATION_METRICS"


def test_workbench_evaluates_metrics_deterministically():
    result = evaluate_blueprint(
        _complete_blueprint(
            {
                "closed_trades": 120,
                "profit_factor": 1.3,
                "recent_120d_pnl_pct": 2.0,
                "holdout_pnl_pct": 1.0,
                "stress_pnl_pct": 1.0,
                "shifted_random_control_lift": True,
                "max_drawdown_pct": 10.0,
            }
        )
    )

    assert result["decision"] == "RESEARCH_MORE"
    assert result["reason"] == "PASSED_RESEARCH_GATES_NO_PROMOTION"
    assert result["live_promotion"] is False


def test_build_report_loads_only_blueprints():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp_path = Path(tmp)
        blueprint_dir = tmp_path / "blueprints"
        idea_dir = tmp_path / "ideas"
        blueprint_dir.mkdir()
        idea_dir.mkdir()
        (blueprint_dir / "one.json").write_text(json.dumps(_complete_blueprint()), encoding="utf-8")
        (idea_dir / "raw.json").write_text(json.dumps(_complete_blueprint()), encoding="utf-8")

        report = build_report("SOL", blueprint_dir)

    assert report["blueprint_count"] == 1
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["decision_counts"] == {"BLOCKED": 1}


def test_default_workbench_report_is_research_only():
    report = build_report("SOL", ROOT / "analysis" / "strategy_factory" / "blueprints")

    assert report["blueprint_count"] == 3
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert set(report["decision_counts"]) == {"BLOCKED"}
