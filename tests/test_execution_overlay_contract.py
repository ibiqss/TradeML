from datetime import datetime, timezone

import pytest

from analysis.strategy_factory.execution_overlay_contract import (
    OVERLAY_ID,
    PARENT_CONTRACTS,
    ExecutionOverlaySpec,
    event_id,
    planned_entry_time,
    validate_parent_event,
)


def test_overlay_spec_is_research_only_and_roster_locked():
    spec = ExecutionOverlaySpec()
    ok, errors = spec.validate()
    assert ok, errors
    payload = spec.to_dict()
    assert payload["overlay_id"] == OVERLAY_ID
    assert payload["timing_offsets"] == [0, 1, 3, 6, 12]
    assert payload["profit_exit_enabled"] is False
    assert payload["live_execution_enabled"] is False


def test_parent_planned_entry_and_version_are_explicit():
    event = {
        "candidate_id": "LONG_FROZEN_CORE_69K",
        "candidate_version": "parent_v1",
        "symbol": "BTC",
        "side": "LONG",
        "signal_time": "2026-01-01T00:00:00+00:00",
        "entry_time": "2026-01-01T05:00:00+00:00",
    }
    meta = validate_parent_event(event)
    assert meta["planned_entry_time"] == planned_entry_time(event["candidate_id"], event["signal_time"])
    assert meta["horizon_hours"] == 48
    assert meta["extension_horizon_hours"] == 96


def test_eth_long_extension_is_not_allowed():
    event = {
        "candidate_id": "LONG_FROZEN_CORE_69K",
        "candidate_version": "parent_v1",
        "symbol": "ETH",
        "side": "LONG",
        "signal_time": "2026-01-01T00:00:00+00:00",
        "entry_time": "2026-01-01T05:00:00+00:00",
        "horizon_hours": 96,
    }
    with pytest.raises(ValueError, match="invalid parent horizon"):
        from analysis.strategy_factory.execution_overlay_runner import _parent_horizon_hours

        _parent_horizon_hours(event, validate_parent_event(event))


def test_event_id_is_deterministic_and_mode_specific():
    kwargs = dict(
        candidate_id="SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
        candidate_version="parent_v1",
        symbol="SOL",
        signal_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    assert event_id(**kwargs, mode="BASE_1H_REFERENCE", timing_variant="parent_schedule") == event_id(
        **kwargs, mode="BASE_1H_REFERENCE", timing_variant="parent_schedule"
    )
    assert event_id(**kwargs, mode="BASE_1H_REFERENCE", timing_variant="parent_schedule") != event_id(
        **kwargs, mode="5M_ATTRIBUTION_OHLC", timing_variant="offset_0"
    )
