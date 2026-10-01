from __future__ import annotations

import pandas as pd
import pytest

from analysis.strategy_factory.opportunity_aware_rotation_lab import RotationPolicy, _eligible, _pnl_bucket, _state


def test_pnl_bucket_boundaries_are_stable():
    assert _pnl_bucket(-0.01) == "NEG"
    assert _pnl_bucket(0.0) == "P0_200"
    assert _pnl_bucket(199.99) == "P0_200"
    assert _pnl_bucket(200.0) == "P200_600"
    assert _pnl_bucket(600.0) == "P600_PLUS"


def test_opposite_only_requires_age_and_opposite_side():
    policy = RotationPolicy("x", "opposite_only", minimum_age_hours=6, advantage_buffer_bps=0.0)
    incumbent = {"side": "LONG", "priority": 2}
    incoming = {"side": "SHORT", "priority": 3}
    assert not _eligible(policy, incumbent, incoming, 5.99)
    assert _eligible(policy, incumbent, incoming, 6.0)
    assert not _eligible(policy, incumbent, {"side": "LONG", "priority": 1}, 6.0)


def test_priority_or_opposite_accepts_better_priority_without_side_flip():
    policy = RotationPolicy("x", "priority_or_opposite", minimum_age_hours=0, advantage_buffer_bps=0.0)
    incumbent = {"side": "LONG", "priority": 3}
    assert _eligible(policy, incumbent, {"side": "LONG", "priority": 2}, 0.0)
    assert not _eligible(policy, incumbent, {"side": "LONG", "priority": 4}, 0.0)
    assert _eligible(policy, incumbent, {"side": "SHORT", "priority": 4}, 0.0)


def test_rotation_state_does_not_see_current_open_candles_close():
    index = pd.date_range("2026-01-01", periods=4, freq="1h", tz="UTC")
    frame = pd.DataFrame({"close": [100.0, 101.0, 102.0, 200.0]}, index=index)
    incumbent = {"entry_time": index[0], "entry_price": 100.0, "side": "LONG"}
    state = _state(frame, incumbent, index[3], mark_price=103.0)
    assert state["momentum6_bps"] == pytest.approx(200.0)
    assert state["current_return_bps"] == pytest.approx(300.0)
