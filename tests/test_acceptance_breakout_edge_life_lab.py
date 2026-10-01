# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd

from analysis.strategy_factory.acceptance_breakout_edge_life_lab import (
    _barrier,
    _frozen_hypothesis,
    _generic_continuation_signal,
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
            "atr14": 0.25,
        },
        index=index,
    )


def test_frozen_hypothesis_is_one_exact_sideways_shock_definition():
    hypothesis = _frozen_hypothesis()

    assert hypothesis.family == "buy_acceptance_breakout_long"
    assert hypothesis.regime == "SIDEWAYS_SHOCK"
    assert hypothesis.side == "LONG"
    assert hypothesis.params["range_expansion"] == 1.05


def test_barrier_uses_next_open_and_stop_precedes_target_on_same_bar():
    frame = _frame(8)
    frame.loc[frame.index[1], "open"] = 100.0
    frame.loc[frame.index[1], "high"] = 100.5
    frame.loc[frame.index[1], "low"] = 99.5

    result = _barrier(frame, frame.index[0], 1.0, 1.0, 1)

    assert result["outcome"] == "STOP"
    assert result["bars_held"] == 1


def test_generic_continuation_control_requires_causal_features():
    frame = _frame(80)
    frame["range"] = frame["high"] - frame["low"]
    frame["high20_prev"] = frame["high"].shift(1).rolling(20, min_periods=20).max()
    frame["close_location"] = 0.8
    frame["rvol20"] = 1.2

    signal = _generic_continuation_signal(frame)

    assert signal.dtype == bool
    assert not signal.iloc[:20].any()
