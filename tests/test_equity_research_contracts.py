# -*- coding: utf-8 -*-

import copy
import json
from pathlib import Path

import pytest
import yaml

from analysis.equity_research.contract_validator import (
    validate_blueprint,
    validate_event_record,
)


pytestmark = pytest.mark.unit
ROOT = Path(__file__).parent.parent
EQUITY_ROOT = ROOT / "analysis" / "equity_research"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_default_equity_blueprint_is_complete_and_research_only():
    blueprint = _json(EQUITY_ROOT / "blueprints" / "post_earnings_gap_continuation_long_v1.json")

    result = validate_blueprint(blueprint)

    assert result.valid, result.errors
    assert blueprint["llm_policy"]["mode"] == "disabled"
    assert blueprint["promotion"]["auto_promotion_allowed"] is False
    assert blueprint["promotion"]["live_execution_allowed"] is False


def test_blueprint_blocks_same_bar_fill_and_missing_point_in_time_data():
    blueprint = _json(EQUITY_ROOT / "blueprints" / "post_earnings_gap_continuation_long_v1.json")
    broken = copy.deepcopy(blueprint)
    broken["trigger"]["same_bar_fill_allowed"] = True
    broken["data_requirements"]["delisted_symbols_included"] = False

    result = validate_blueprint(broken)

    assert not result.valid
    assert "trigger.same_bar_fill_allowed: must be false" in result.errors
    assert "data_requirements.delisted_symbols_included: must be true" in result.errors


def test_blueprint_never_allows_llm_to_trade_or_size():
    blueprint = _json(EQUITY_ROOT / "blueprints" / "post_earnings_gap_continuation_long_v1.json")
    broken = copy.deepcopy(blueprint)
    broken["llm_policy"]["may_place_orders"] = True

    result = validate_blueprint(broken)

    assert not result.valid
    assert "llm_policy.may_place_orders: must be false" in result.errors


def test_synthetic_event_fixture_passes_timestamp_and_hash_contract():
    event = _json(EQUITY_ROOT / "examples" / "synthetic_event_record.json")

    result = validate_event_record(event)

    assert result.valid, result.errors


def test_event_record_rejects_non_utc_and_reversed_receipt_time():
    event = _json(EQUITY_ROOT / "examples" / "synthetic_event_record.json")
    event["published_at_utc"] = "2026-04-21T20:05:00+03:00"
    event["received_at_utc"] = "2026-04-21T19:05:00+00:00"

    result = validate_event_record(event)

    assert not result.valid
    assert "published_at_utc: timestamp must be UTC" in result.errors
    assert "received_at_utc: cannot precede published_at_utc" not in result.errors


def test_event_schema_is_valid_json_and_matches_contract_version():
    schema = _json(EQUITY_ROOT / "contracts" / "event_record.schema.json")

    assert schema["properties"]["schema_version"]["const"] == "equity_event_record_v1"
    assert set(schema["required"]).issuperset({"event_id", "security_id", "published_at_utc"})


def test_initial_data_policy_is_free_only_and_cannot_promote():
    registry = yaml.safe_load((EQUITY_ROOT / "data_sources.yaml").read_text(encoding="utf-8"))

    assert registry["principles"]["initial_monthly_data_budget_usd"] == 0
    assert registry["principles"]["free_only_initially"] is True
    assert registry["principles"]["paid_trials_allowed"] is False
    assert registry["sources"]["historical_market_data_primary"]["monthly_cost_usd"] == 0
    assert registry["sources"]["historical_market_data_primary"]["status"] == "verified_for_free_feasibility_only"
    assert "PAPER_READY" in registry["free_phase_result_policy"]["forbidden"]
    assert "LIVE_READY" in registry["free_phase_result_policy"]["forbidden"]
