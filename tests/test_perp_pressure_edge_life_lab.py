# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd

from analysis.strategy_factory.perp_pressure_edge_life_lab import (
    _barrier_outcome,
    _directional_path,
    _independent_events,
)


def _frame(rows: int = 12) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=rows, freq="h")
    close = np.linspace(100.0, 101.0, rows)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "atr_14": 0.25,
        },
        index=index,
    )


def test_independence_filters_by_frame_position_not_number_of_events():
    frame = _frame(100)
    signal = pd.Series(
        ["LONG", "SHORT", "LONG"],
        index=[frame.index[0], frame.index[10], frame.index[50]],
        dtype=object,
    )

    result = _independent_events(frame, signal)

    assert list(result.index) == [frame.index[0], frame.index[50]]


def test_directional_path_uses_next_open_and_side():
    frame = _frame(12)
    frame.loc[frame.index[2], "close"] = 102.0
    frame.loc[frame.index[2], "high"] = 102.0

    result = _directional_path(frame, frame.index[1], "LONG", 1)

    assert result is not None
    assert result["entry_timestamp"] == frame.index[2]
    assert result["gross_forward_bps"] > 0.0


def test_barrier_same_bar_is_conservative_stop_first():
    frame = _frame(6)
    frame.loc[frame.index[1], "high"] = 101.0
    frame.loc[frame.index[1], "low"] = 99.0

    result = _barrier_outcome(frame, frame.index[0], "LONG", 1.0, 1.0, 1)

    assert result["outcome"] == "STOP"
