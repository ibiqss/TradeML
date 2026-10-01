from __future__ import annotations

import pandas as pd

from analysis.strategy_factory.candidate_profit_harvest_lab import ProfitPolicy, _continuation_ok, _policies


def test_long_continuation_uses_only_observed_path():
    frame = pd.DataFrame(
        {"open": [100, 101, 102, 103], "high": [101, 102, 103, 104], "low": [99, 100, 101, 102], "close": [100, 101, 102, 103]},
        index=pd.date_range("2026-01-01", periods=4, freq="1h", tz="UTC"),
    )
    policy = ProfitPolicy("x", "extension", extension_bars=24, extension_min_return_bps=100, extension_max_bars_since_high=1)
    assert _continuation_ok(frame, 0, 3, "LONG", 100.0, policy)


def test_short_continuation_direction_is_normalized():
    frame = pd.DataFrame(
        {"open": [100, 99, 98, 97], "high": [101, 100, 99, 98], "low": [99, 98, 97, 96], "close": [100, 99, 98, 97]},
        index=pd.date_range("2026-01-01", periods=4, freq="1h", tz="UTC"),
    )
    policy = ProfitPolicy("x", "extension", extension_bars=24, extension_min_return_bps=100, extension_max_bars_since_high=1)
    assert _continuation_ok(frame, 0, 3, "SHORT", 100.0, policy)


def test_profit_grid_includes_short_and_medium_extensions():
    names = {policy.name for policy in _policies()}
    assert "extend6_ret400_stale3" in names
    assert "extend18_ret600_stale3" in names
    assert "extend48_ret400_stale6" in names
