# -*- coding: utf-8 -*-

import pandas as pd

from analysis.strategy_factory.per_coin_alpha_scout_lab import (
    _long_return_series,
    _non_overlap_events,
)


def test_long_return_uses_next_open_and_exact_horizon_close():
    index = pd.date_range("2026-01-01", periods=8, freq="1h")
    frame = pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0],
            "close": [100.5, 101.5, 102.5, 110.0, 104.5, 105.5, 106.5, 107.5],
        },
        index=index,
    )

    returns = _long_return_series(frame, 3, total_cost_bps=0.0)

    assert returns.loc[index[0]] == (110.0 / 101.0 - 1.0) * 10000.0


def test_non_overlap_rejects_signal_on_exit_candle():
    index = pd.date_range("2026-01-01", periods=12, freq="1h")
    signal = pd.Series(False, index=index)
    signal.iloc[[0, 3, 4, 8]] = True

    events = _non_overlap_events(
        signal,
        3,
        start=index[0],
        end=index[-1] + pd.Timedelta(hours=1),
    )

    assert events.tolist() == [index[0], index[4], index[8]]
