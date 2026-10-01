from __future__ import annotations

import pandas as pd

from analysis.strategy_factory.high_vol_long_h120_flow_confirmation_lab import _event_indices


def _frame(*, signal_delta: float = 0.10, confirm_delta: float = 0.10, confirm_close: float = 105.0) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=150, freq="5min", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "atr_rel288": 1.0,
            "ret48": 0.0,
            "high48_prev": 100.0,
            "close_location": 0.5,
            "flow12": 0.0,
            "flow": 0.0,
        },
        index=index,
    )
    impulse = 2
    trigger = 6
    frame.loc[index[impulse], ["atr_rel288", "ret48", "high48_prev", "close_location", "flow12", "close", "high", "low"]] = [
        1.3,
        0.03,
        100.0,
        0.8,
        0.01,
        106.0,
        107.0,
        104.0,
    ]
    frame.loc[index[trigger], ["low", "high", "close", "flow12", "flow"]] = [103.0, 105.5, 105.0, 0.03, signal_delta]
    frame.loc[index[trigger + 1], ["low", "high", "close", "flow"]] = [104.0, max(confirm_close, 105.0), confirm_close, confirm_delta]
    return frame


def test_flow_confirmation_entry_indices_are_causal() -> None:
    frame = _frame()
    scope_start = frame.index[0]

    assert _event_indices(frame, scope_start, "control_flow12") == [6]
    assert _event_indices(frame, scope_start, "signal_bar_delta_positive") == [6]
    assert _event_indices(frame, scope_start, "next_bar_delta_positive") == [7]
    assert _event_indices(frame, scope_start, "next_bar_delta_positive_hold") == [7]


def test_next_bar_confirmation_blocks_negative_entry_flow() -> None:
    frame = _frame(confirm_delta=-0.20, confirm_close=104.0)
    scope_start = frame.index[0]

    assert _event_indices(frame, scope_start, "control_flow12") == [6]
    assert _event_indices(frame, scope_start, "signal_bar_delta_positive") == [6]
    assert _event_indices(frame, scope_start, "next_bar_delta_positive") == []
    assert _event_indices(frame, scope_start, "next_bar_delta_positive_hold") == []


def test_hold_variant_requires_trigger_close_preservation() -> None:
    frame = _frame(confirm_delta=0.20, confirm_close=104.5)
    scope_start = frame.index[0]

    assert _event_indices(frame, scope_start, "next_bar_delta_positive") == [7]
    assert _event_indices(frame, scope_start, "next_bar_delta_positive_hold") == []
