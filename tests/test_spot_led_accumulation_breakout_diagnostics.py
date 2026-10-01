import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory.spot_led_accumulation_breakout_diagnostics import (
    _accepted_signal,
    _forward_return_bps,
    signal_variants,
)


def _frame(rows=100):
    index = pd.date_range("2026-01-01", periods=rows, freq="h")
    frame = pd.DataFrame(index=index)
    frame["open"] = 100.0
    frame["high"] = 101.0
    frame["low"] = 99.0
    frame["close"] = 100.0
    frame["prior_48h_high"] = 105.0
    frame["first_breakout"] = False
    frame["book_depth_context_ready"] = True
    frame["spot_perp_flow_ready"] = True
    frame["spot_led_accumulation"] = False
    frame["spot_only_accumulation"] = False
    frame["perp_substitution_accumulation"] = False
    frame["displayed_ask_withdrawal"] = False
    return frame


def test_accepted_signal_fires_only_on_second_closed_candle():
    frame = _frame()
    frame.iloc[60, frame.columns.get_loc("first_breakout")] = True
    frame.iloc[60, frame.columns.get_loc("close")] = 106.0
    frame.iloc[61, frame.columns.get_loc("close")] = 106.5
    setup = pd.Series(False, index=frame.index)
    setup.iloc[60] = True
    signal = _accepted_signal(frame, setup)
    assert not bool(signal.iloc[60])
    assert bool(signal.iloc[61])


def test_signal_variants_keep_price_only_as_broadest_baseline():
    frame = _frame()
    frame.iloc[60, frame.columns.get_loc("first_breakout")] = True
    frame.iloc[60, frame.columns.get_loc("close")] = 106.0
    frame.iloc[61, frame.columns.get_loc("close")] = 106.5
    variants = signal_variants(frame)
    assert variants["price_only"].sum() == 1
    assert variants["full"].sum() == 0


def test_forward_return_uses_next_open_and_cost():
    frame = _frame()
    frame.iloc[11, frame.columns.get_loc("open")] = 100.0
    frame.iloc[14, frame.columns.get_loc("close")] = 102.0
    out = _forward_return_bps(frame, 4)
    assert out.iloc[10] == pytest.approx(180.0)


def test_last_bar_change_does_not_change_past_accepted_signals():
    frame = _frame()
    frame.iloc[60, frame.columns.get_loc("first_breakout")] = True
    frame.iloc[60, frame.columns.get_loc("close")] = 106.0
    frame.iloc[61, frame.columns.get_loc("close")] = 106.5
    setup = pd.Series(False, index=frame.index)
    setup.iloc[60] = True
    before = _accepted_signal(frame, setup)
    changed = frame.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] = 10_000.0
    after = _accepted_signal(changed, setup)
    pd.testing.assert_series_equal(before.iloc[:-1], after.iloc[:-1])
