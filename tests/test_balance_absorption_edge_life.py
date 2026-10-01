import json

import pandas as pd

from analysis.strategy_factory.balance_absorption_edge_life_lab import (
    PRIMARY_BARRIER,
    _barrier_outcome,
    _frozen_signal,
)


def _bars(rows):
    index = pd.date_range("2026-01-01", periods=len(rows), freq="h")
    frame = pd.DataFrame(rows, index=index)
    return frame


def test_primary_barrier_marks_same_bar_touch_ambiguous():
    frame = _bars(
        [
            {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "atr_14": 1.0},
            {"open": 100.0, "high": 101.2, "low": 98.8, "close": 100.0, "atr_14": 1.0},
            {"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "atr_14": 1.0},
        ]
    )
    result = _barrier_outcome(frame, 0, 1.0, 1.0, 2)
    assert result["outcome"] == "AMBIGUOUS"
    assert result["gross_pnl_bps"] is None


def test_delayed_signal_is_exactly_two_closed_candles_after_setup():
    frame = _bars(
        [
            {"open": 100, "high": 101, "low": 99, "close": 100.5, "atr_14": 1, "low20_prev": 100, "balance_state": True, "close_location_pct": 0.75, "large_flow_ready": True, "agg_large_sell_quote_10k": 10, "large_sell_p90_10k_240": 5, "large_delta_ratio_10k": -0.1},
            {"open": 100, "high": 101, "low": 99, "close": 100, "atr_14": 1, "low20_prev": 100, "balance_state": True, "close_location_pct": 0.6, "large_flow_ready": True, "agg_large_sell_quote_10k": 0, "large_sell_p90_10k_240": 5, "large_delta_ratio_10k": 0.0},
            {"open": 100, "high": 101, "low": 99, "close": 100, "atr_14": 1, "low20_prev": 100, "balance_state": True, "close_location_pct": 0.6, "large_flow_ready": True, "agg_large_sell_quote_10k": 0, "large_sell_p90_10k_240": 5, "large_delta_ratio_10k": 0.0},
            {"open": 100, "high": 101, "low": 99, "close": 100, "atr_14": 1, "low20_prev": 100, "balance_state": True, "close_location_pct": 0.6, "large_flow_ready": True, "agg_large_sell_quote_10k": 0, "large_sell_p90_10k_240": 5, "large_delta_ratio_10k": 0.0},
            {"open": 100, "high": 101, "low": 99, "close": 100, "atr_14": 1, "low20_prev": 100, "balance_state": True, "close_location_pct": 0.6, "large_flow_ready": True, "agg_large_sell_quote_10k": 0, "large_sell_p90_10k_240": 5, "large_delta_ratio_10k": 0.0},
            {"open": 100, "high": 101, "low": 99, "close": 100, "atr_14": 1, "low20_prev": 100, "balance_state": True, "close_location_pct": 0.6, "large_flow_ready": True, "agg_large_sell_quote_10k": 0, "large_sell_p90_10k_240": 5, "large_delta_ratio_10k": 0.0},
        ]
    )
    setup, signal = _frozen_signal(frame)
    assert bool(setup.iloc[0]) is True
    assert bool(signal.iloc[0]) is False
    assert bool(signal.iloc[1]) is False
    assert bool(signal.iloc[2]) is True


def test_protocol_is_frozen_and_research_only():
    with open("analysis/strategy_factory/protocols/balance_lower_sell_absorption_edge_life_1h_730d_v1.json", encoding="utf-8") as handle:
        protocol = json.load(handle)
    assert protocol["status"] == "FROZEN_RESEARCH_ONLY"
    assert protocol["universe"]["timeframe"] == "1h"
    assert protocol["universe"]["primary_window"]["lookback_days"] == 730
    assert protocol["prohibited_actions"]
