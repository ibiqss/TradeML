# -*- coding: utf-8 -*-

import json
import sys
import tempfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.workbench_1h import build_report, evaluate_blueprint  # noqa: E402


def _complete_blueprint(metrics=None, mechanism_id="test_mechanism", mechanism_sha256=None) -> dict:
    data = {
        "id": "test_blueprint",
        "name": "Test Blueprint",
        "mechanism_id": mechanism_id,
        "market_mechanism": "mechanism",
        "setup": {"context": "setup"},
        "trigger": {"type": "trigger"},
        "confirmation": {"required": ["flow"]},
        "invalidation": {"conditions": ["invalid"]},
        "exit_model": {"type": "exit"},
        "risk_model": {"risk": "small"},
        "validation_gates": {"gate_set": "standard_1h_v1"},
    }
    if mechanism_sha256 is not None:
        data["mechanism_sha256"] = mechanism_sha256
    if metrics is not None:
        data["validation_metrics"] = metrics
    return data


def _diagnostics_report(path: Path, mechanism_id: str = "test_mechanism", action: str = "BLUEPRINT_READY") -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": "mechanism_diagnostics_v1",
                "report": "test",
                "symbol": "SOL",
                "timeframe": "1h",
                "research_only": True,
                "live_promotion": False,
                "strategy_candidate_generation": False,
                "diagnostics": [{"mechanism_id": mechanism_id, "next_action": action}],
            }
        ),
        encoding="utf-8",
    )
    return path


def _diagnostics_report_with_hash(
    path: Path,
    mechanism_id: str = "test_mechanism",
    action: str = "BLUEPRINT_READY",
    mechanism_sha256: str = "hash",
) -> Path:
    _diagnostics_report(path, mechanism_id, action)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["diagnostics"][0]["mechanism_sha256"] = mechanism_sha256
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _validation_report(metrics_dir: Path, blueprint_id: str, metrics: dict) -> Path:
    path = metrics_dir / f"{blueprint_id}_validation_report.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "strategy_blueprint_validation_v1",
                "report": "test",
                "symbol": "SOL",
                "timeframe": "1h",
                "research_only": True,
                "live_promotion": False,
                "strategy_candidate_generation": False,
                "blueprint": {
                    "id": blueprint_id,
                    "mechanism_id": "test_mechanism",
                },
                "execution": {"validation_metrics": metrics},
            }
        ),
        encoding="utf-8",
    )
    return path


def test_workbench_blocks_incomplete_blueprint():
    result = evaluate_blueprint({"id": "bad", "market_mechanism": "x"})

    assert result["decision"] == "BLOCKED"
    assert result["reason"] == "BACKTEST_BLOCKED_INCOMPLETE_BLUEPRINT"
    assert not result["strategy_candidate_generation"]


def test_workbench_blocks_complete_blueprint_without_metrics():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        report_path = _diagnostics_report(Path(tmp) / "diagnostics.json")
        result = evaluate_blueprint(
            _complete_blueprint(),
            diagnostics_report_path=report_path,
        )

    assert result["blueprint_validation"]["complete"]
    assert result["decision"] == "BLOCKED"
    assert result["reason"] == "BACKTEST_BLOCKED_NO_VALIDATION_METRICS"


def test_workbench_allows_blueprint_only_research_without_mechanism_review():
    result = evaluate_blueprint(_complete_blueprint(mechanism_id=""))

    assert result["decision"] == "BLOCKED"
    assert result["reason"] == "BACKTEST_BLOCKED_NO_VALIDATION_METRICS"
    assert result["mechanism_review_status"] == "not_required"


def test_workbench_blocks_stale_diagnostics_hash():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        report_path = _diagnostics_report_with_hash(
            Path(tmp) / "diagnostics.json",
            mechanism_sha256="old-hash",
        )
        result = evaluate_blueprint(
            _complete_blueprint(mechanism_sha256="new-hash"),
            diagnostics_report_path=report_path,
            mechanism_hashes={"test_mechanism": "new-hash"},
        )

    assert result["decision"] == "BLOCKED"
    assert result["reason"] == "STALE_MECHANISM_DIAGNOSTICS_HASH_MISMATCH"


def test_workbench_blocks_blueprint_mechanism_hash_mismatch():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        report_path = _diagnostics_report_with_hash(
            Path(tmp) / "diagnostics.json",
            mechanism_sha256="new-hash",
        )
        result = evaluate_blueprint(
            _complete_blueprint(mechanism_sha256="old-hash"),
            diagnostics_report_path=report_path,
            mechanism_hashes={"test_mechanism": "new-hash"},
        )

    assert result["decision"] == "BLOCKED"
    assert result["reason"] == "BLUEPRINT_MECHANISM_SHA256_MISMATCH"


def test_workbench_evaluates_metrics_deterministically():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp_path = Path(tmp)
        report_path = _diagnostics_report(tmp_path / "diagnostics.json")
        _validation_report(
            tmp_path,
            "test_blueprint",
            {
                "closed_trades": 120,
                "profit_factor": 1.3,
                "recent_120d_pnl_pct": 2.0,
                "holdout_pnl_pct": 1.0,
                "stress_pnl_pct": 1.0,
                "shifted_random_control_lift": True,
                "backtest_ledger_audit_pass": True,
                "stress_backtest_ledger_audit_pass": True,
                "walk_forward_pass": True,
                "monte_carlo_pass": True,
                "scenario_stress_pass": True,
                "max_drawdown_pct": 10.0,
            },
        )
        result = evaluate_blueprint(
            _complete_blueprint(),
            metrics_dir=tmp_path,
            diagnostics_report_path=report_path,
        )

    assert result["decision"] == "RESEARCH_MORE"
    assert result["reason"] == "PASSED_RESEARCH_GATES_NO_PROMOTION"
    assert result["live_promotion"] is False
    assert result["validation_metrics_source"] == "validation_report"


def test_workbench_ignores_inline_blueprint_metrics():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        report_path = _diagnostics_report(Path(tmp) / "diagnostics.json")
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
            ),
            diagnostics_report_path=report_path,
        )

    assert result["decision"] == "BLOCKED"
    assert result["reason"] == "BACKTEST_BLOCKED_NO_VALIDATION_METRICS"
    assert result["validation_metrics_source"] == "missing"


def test_workbench_allows_regime_conditional_mechanism_gate():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        report_path = _diagnostics_report(Path(tmp) / "diagnostics.json", action="REGIME_CONDITIONAL")
        result = evaluate_blueprint(
            _complete_blueprint(),
            diagnostics_report_path=report_path,
        )

    assert result["decision"] == "BLOCKED"
    assert result["reason"] == "BACKTEST_BLOCKED_NO_VALIDATION_METRICS"
    assert result["mechanism_review_status"] == "REGIME_CONDITIONAL"


def test_workbench_rejects_validation_report_without_contract():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp_path = Path(tmp)
        report_path = _diagnostics_report(tmp_path / "diagnostics.json")
        (tmp_path / "test_blueprint_validation_report.json").write_text(
            json.dumps(
                {
                    "execution": {
                        "validation_metrics": {
                            "closed_trades": 120,
                            "profit_factor": 9.9,
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        result = evaluate_blueprint(
            _complete_blueprint(),
            metrics_dir=tmp_path,
            diagnostics_report_path=report_path,
        )

    assert result["decision"] == "BLOCKED"
    assert result["reason"] == "BACKTEST_BLOCKED_NO_VALIDATION_METRICS"
    assert result["validation_metrics_source"] == "missing"


def test_build_report_loads_only_blueprints():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp_path = Path(tmp)
        blueprint_dir = tmp_path / "blueprints"
        idea_dir = tmp_path / "ideas"
        blueprint_dir.mkdir()
        idea_dir.mkdir()
        (blueprint_dir / "one.json").write_text(json.dumps(_complete_blueprint()), encoding="utf-8")
        (idea_dir / "raw.json").write_text(json.dumps(_complete_blueprint()), encoding="utf-8")

        diagnostics = _diagnostics_report(tmp_path / "diagnostics.json")
        report = build_report("SOL", blueprint_dir, diagnostics_report_path=diagnostics)

    assert report["blueprint_count"] == 1
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["decision_counts"] == {"BLOCKED": 1}


def test_default_workbench_report_is_research_only():
    report = build_report("SOL", ROOT / "analysis" / "strategy_factory" / "blueprints")

    assert report["blueprint_count"] >= 0
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert isinstance(report["decision_counts"], dict)
