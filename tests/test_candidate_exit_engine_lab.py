from __future__ import annotations

import pandas as pd

from analysis.strategy_factory.candidate_exit_engine_lab import ExitHypothesis, _gross, _initial_levels


def _frame() -> pd.DataFrame:
    index = pd.date_range("2026-01-01T00:00:00Z", periods=60, freq="1h")
    frame = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "atr14": 2.0, "ema20": 100.0}, index=index)
    return frame


def test_hard_stops_are_directional_and_capped():
    frame = _frame()
    entry_time = frame.index[50]
    hypothesis = ExitHypothesis("x", "guard", "test", hard_stop_bps=300)
    long_stop, _, long_meta = _initial_levels({"candidate_id": "L", "side": "LONG", "entry_price": 100.0, "entry_time": entry_time}, frame, hypothesis)
    short_stop, _, short_meta = _initial_levels({"candidate_id": "S", "side": "SHORT", "entry_price": 100.0, "entry_time": entry_time}, frame, hypothesis)
    assert long_stop == 97.0
    assert short_stop == 103.0
    assert long_meta["initial_stop_distance_bps"] == 300.0
    assert short_meta["initial_stop_distance_bps"] == 300.0


def test_structural_stop_uses_only_pre_entry_history():
    frame = _frame()
    entry_time = frame.index[50]
    frame.loc[entry_time, "low"] = 50.0
    hypothesis = ExitHypothesis("x", "structure", "test", structural_lookback=20, structural_buffer_atr=0.0)
    stop, _, _ = _initial_levels({"candidate_id": "L", "side": "LONG", "entry_price": 100.0, "entry_time": entry_time}, frame, hypothesis)
    assert stop == 99.0


def test_short_and_long_returns_share_entry_denominator():
    assert _gross("LONG", 100.0, 102.0) == 200.0
    assert _gross("SHORT", 100.0, 98.0) == 200.0
