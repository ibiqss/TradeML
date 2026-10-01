import pandas as pd
import json

import analysis.strategy_factory.shadow_paper_parity_audit_2026 as parity_audit
from analysis.strategy_factory.shadow_paper_parity_audit_2026 import (
    compare_events,
    runtime_universe_status,
)


def test_compare_events_requires_exact_component_and_timestamp_match():
    expected = pd.DataFrame(
        [
            {
                "symbol": "BTC",
                "signal_time": pd.Timestamp("2026-01-01 10:00:00"),
                "component": "component_a",
            }
        ]
    )
    actual = [
        {
            "symbol": "BTC",
            "signal_time": "2026-01-01T10:00:00",
            "expected_component": "component_a",
            "actual_component": "component_a",
            "actual_signal": "LONG",
        }
    ]

    result = compare_events(expected, actual)

    assert result["pass"] is True
    assert result["matched_events"] == 1
    assert result["match_rate"] == 1.0


def test_compare_events_blocks_wrong_component_even_when_signal_exists():
    expected = pd.DataFrame(
        [
            {
                "symbol": "ETH",
                "signal_time": pd.Timestamp("2026-01-01 10:00:00"),
                "component": "expected_component",
            }
        ]
    )
    actual = [
        {
            "symbol": "ETH",
            "signal_time": "2026-01-01T10:00:00",
            "expected_component": "expected_component",
            "actual_component": "different_component",
            "actual_signal": "LONG",
        }
    ]

    result = compare_events(expected, actual)

    assert result["pass"] is False
    assert result["missing_event_count"] == 1


def test_runtime_universe_status_includes_btc_eth_sol_and_keeps_live_disabled():
    status = runtime_universe_status(["BTC", "ETH", "SOL"])

    assert status["ready"] is True
    assert status["missing_symbols"] == []
    assert status["strategy_mode"] == "no_trade"
    assert status["research_paper_enabled"] is True
    assert status["research_live_execution_enabled"] is False
    assert status["active_candidate_count"] == 0
    assert status["active_candidate_ids"] == []
    assert status["ml_shadow_mode"] is False
    assert status["ml_shadow_strategy"] is None


def test_runtime_universe_status_uses_declared_candidate_roster(monkeypatch, tmp_path):
    candidate_ids = ["candidate_a", "candidate_b", "candidate_c"]
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "deployment_contract": {
                    "schema_version": "shadow_roster_v1",
                    "candidate_ids": candidate_ids,
                    "live_execution_enabled": False,
                }
            }
        ),
        encoding="utf-8",
    )
    entries = [
        {
            "bundle": {
                "candidate_id": candidate_id,
                "symbols": ["BTCUSDT"],
                "live_execution_enabled": False,
                "live_eligibility": "LIVE_INELIGIBLE",
            }
        }
        for candidate_id in reversed(candidate_ids)
    ]

    monkeypatch.setattr(parity_audit, "REGISTRY", registry)
    monkeypatch.setattr(
        "live_trading.core.shadow_bundle.validate_shadow_registry",
        lambda _path: entries,
    )

    status = parity_audit.runtime_universe_status(["BTC"])

    assert status["ready"] is True
    assert status["registry_entries"] == 3
    assert status["declared_candidate_ids"] == sorted(candidate_ids)
    assert status["active_candidate_ids"] == sorted(candidate_ids)
    assert status["active_candidate_count"] == 3
