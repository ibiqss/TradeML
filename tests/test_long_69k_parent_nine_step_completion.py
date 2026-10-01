"""Contract tests for the nine-step parent completion audit."""

from __future__ import annotations

import json
from pathlib import Path

from analysis.strategy_factory.long_69k_parent_nine_step_completion import (
    _resolve_archived_artifact,
    run,
)
from analysis.strategy_factory.long_69k_parent_final_validation import run as final_validation


ROOT = Path(__file__).resolve().parents[1]


def test_nine_steps_are_explicitly_classified_without_shadow_promotion() -> None:
    report = run()
    assert len(report["steps"]) == 9
    assert [item["number"] for item in report["steps"]] == list(range(1, 10))
    assert report["research_only"] is True
    assert report["shadow_bundle_generation"] is False
    assert report["live_promotion"] is False
    assert report["decision"]["shadow_allowed"] is False
    assert report["decision"]["live_eligible"] is False


def test_parent_reference_matches_frozen_reconstruction() -> None:
    report = run()
    assert report["economic_reference"]["trade_count"] == 250
    assert abs(report["economic_reference"]["net_return_bps"] - 69255.74988684748) < 1e-6
    step1 = report["steps"][0]
    assert step1["status"] == "completed"
    assert step1["result"]["decision"] == "PARENT_CONTRACT_FROZEN"


def test_unresolved_steps_are_not_silently_called_complete() -> None:
    report = run()
    unresolved = set(report["decision"]["unresolved_steps"])
    assert 2 in unresolved  # no validated alternative entry ledger yet
    assert 3 in unresolved  # no OOS context filter
    assert 8 in unresolved  # adds remain disabled pending independent timing
    assert report["steps"][7]["result"]["decision"] == "ADDS_DISABLED"


def test_entry_maturation_report_is_actual_fill_replay() -> None:
    path = _resolve_archived_artifact(ROOT / "analysis/reports/long_69k_parent_entry_maturation_20260831.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["research_only"] is True
    assert payload["contract"]["parent_entry"] == "N+5 open"
    assert payload["baseline_latency4"]["base"]["trade_count"] > 0
    assert {item["latency_bars"] for item in payload["results"]} >= {0, 4, 8}
    assert payload["decision"]["selected_latency"] is None


def test_final_validation_is_clean_and_keeps_wf_caveat_non_promoting() -> None:
    payload = final_validation()
    assert all(payload["checks"].values())
    assert payload["decision"]["status"] == "RESEARCH_COMPLETE_WITH_WF_CAVEAT"
    assert payload["decision"]["shadow_allowed"] is False
    assert payload["decision"]["live_eligible"] is False
