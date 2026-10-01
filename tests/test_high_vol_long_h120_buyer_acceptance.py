from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.strategy_factory.high_vol_long_h120_buyer_acceptance_lab import _acceptance_features


def _frame() -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=420, freq="5min", tz="UTC")
    close = 100.0 * np.cumprod(np.full(len(index), 1.001))
    frame = pd.DataFrame(
        {
            "open": close / 1.001,
            "high": close * 1.001,
            "low": close / 1.002,
            "close": close,
            "close_location": 0.75,
            "flow": 0.10,
            "flow12": 0.03,
            "atr_rel288": 1.0,
            "ret48": 0.0,
            "high48_prev": close * 0.99,
        },
        index=index,
    )
    return frame


def test_price_flow_efficiency_uses_only_prior_rolling_benchmark() -> None:
    frame = _frame()
    signal = 350
    frame.iloc[signal, frame.columns.get_loc("close")] = frame.iloc[signal - 1].close * 1.0001
    frame.iloc[signal, frame.columns.get_loc("open")] = frame.iloc[signal - 1].close
    frame.iloc[signal, frame.columns.get_loc("high")] = frame.iloc[signal].close * 1.001
    frame.iloc[signal, frame.columns.get_loc("low")] = frame.iloc[signal].open * 0.999
    before = _acceptance_features(frame)

    assert bool(before.iloc[signal].buyer_efficiency_accept) is False
    benchmark = float(before.iloc[signal].buyer_efficiency_median_288)

    # Future candles must not alter the closed signal candle's benchmark.
    frame.iloc[signal + 1 :, frame.columns.get_loc("flow")] = 0.90
    frame.iloc[signal + 1 :, frame.columns.get_loc("close")] *= 1.20
    after = _acceptance_features(frame)
    assert float(after.iloc[signal].buyer_efficiency_median_288) == benchmark
    assert bool(after.iloc[signal].buyer_efficiency_accept) is False


def test_latest_impulse_acceptance_uses_most_recent_breakout() -> None:
    frame = _frame()
    signal = 350
    earlier, latest = 342, 347
    for impulse in (earlier, latest):
        frame.iloc[impulse, frame.columns.get_loc("atr_rel288")] = 1.30
        frame.iloc[impulse, frame.columns.get_loc("ret48")] = 0.03
        frame.iloc[impulse, frame.columns.get_loc("close_location")] = 0.80
    frame.iloc[earlier, frame.columns.get_loc("high48_prev")] = 120.0
    frame.iloc[earlier, frame.columns.get_loc("close")] = 121.0
    frame.iloc[latest, frame.columns.get_loc("high48_prev")] = 130.0
    frame.iloc[latest, frame.columns.get_loc("close")] = 131.0
    frame.iloc[signal, frame.columns.get_loc("close")] = 125.0

    result = _acceptance_features(frame)

    assert float(result.iloc[signal].latest_impulse_breakout_level) == 130.0
    assert bool(result.iloc[signal].latest_impulse_accept) is False
