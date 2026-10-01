from types import SimpleNamespace

import pandas as pd

from live_trading.strategies import RegimeShadowCandidateStrategy


COMPONENT = "sideways_long::sell_sweep_delay2::1h::h12"


def _frame(rows: int = 230) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=rows, freq="h")
    frame = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 1000.0,
            "atr": 1.0,
            "sideways_lowvol": True,
            "low20_prev": 99.5,
            "close_location": 0.5,
            "agg_large_sell_quote_10k": 1.0,
            "sell_p90_10k_240": 2.0,
        },
        index=index,
    )
    setup = rows - 3
    frame.iloc[setup, frame.columns.get_loc("low")] = 98.5
    frame.iloc[setup, frame.columns.get_loc("close")] = 100.0
    frame.iloc[setup, frame.columns.get_loc("close_location")] = 0.70
    frame.iloc[setup, frame.columns.get_loc("agg_large_sell_quote_10k")] = 4.0
    frame.iloc[setup, frame.columns.get_loc("sell_p90_10k_240")] = 2.0
    return frame


def test_delayed_sell_sweep_exposes_signal_two_closed_bars_after_setup():
    config = SimpleNamespace(
        symbol="SOL/USDT",
        timeframe="1h",
        strategy_mode="no_trade",
        research_paper_components=[COMPONENT],
    )
    decision = RegimeShadowCandidateStrategy(config).analyze(_frame())

    assert decision.signal == "LONG"
    assert decision.metadata["component"] == COMPONENT
    assert decision.metadata["candidate_id"] == "SIDEWAYS_LONG_SELL_SWEEP_DELAY2_H16"
    assert decision.metadata["exit_bars"] == 16
    assert decision.metadata["entry_delay_bars"] == 2
    assert decision.metadata["context_fresh"] is True
    assert decision.metadata["shadow_only"] is True
    assert decision.metadata["execution_allowed"] is False


def test_delayed_sell_sweep_requires_setup_flow_and_does_not_fall_through():
    frame = _frame()
    frame.iloc[-3, frame.columns.get_loc("agg_large_sell_quote_10k")] = 1.0
    config = SimpleNamespace(
        symbol="SOL/USDT",
        timeframe="1h",
        strategy_mode="no_trade",
        research_paper_components=[COMPONENT],
    )
    decision = RegimeShadowCandidateStrategy(config).analyze(frame)

    assert decision.signal is None
    assert decision.metadata["component"] == COMPONENT
