"""Fast contract checks for the stop-aware LONG parent readiness runner."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_execution_blueprint_is_research_only_and_disables_unvalidated_adds() -> None:
    path = ROOT / "analysis/strategy_factory/blueprints/long_69k_parent_execution_v2.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["research_only"] is True
    assert payload["strategy_candidate_generation"] is False
    assert payload["live_promotion"] is False
    assert payload["risk_model"]["adds"]["enabled"] is False
    assert payload["trigger"]["entry"].startswith("Open a parent long only at N+5")


def test_execution_blueprint_uses_realised_stop_aware_scheduler() -> None:
    path = ROOT / "analysis/strategy_factory/blueprints/long_69k_parent_execution_v2.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "same catastrophe-stop policy" in payload["setup"]["portfolio_scheduler"]
    assert "adverse opening price" in payload["invalidation"]["catastrophe_stop"]
    assert payload["exit_model"]["exit_priority"][0] == "catastrophe stop"
