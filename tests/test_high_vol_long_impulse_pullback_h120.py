from types import SimpleNamespace

import pandas as pd

from live_trading.strategies import RegimeShadowCandidateStrategy


COMPONENT = "high_vol_long::impulse_pullback_reclaim::5m::h120"


def _frame(rows: int = 230) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=rows, freq="5min")
    frame = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "atr": 1.0,
            "atr_rel288": 1.0,
            "ret48": 0.0,
            "high48_prev": 100.0,
            "close_location": 0.5,
            "flow12": 0.0,
            "open_interest_ready": True,
        },
        index=index,
    )
    impulse = rows - 5
    reclaim = rows - 1
    frame.iloc[impulse, frame.columns.get_loc("close")] = 102.0
    frame.iloc[impulse, frame.columns.get_loc("high")] = 102.5
    frame.iloc[impulse, frame.columns.get_loc("high48_prev")] = 100.0
    frame.iloc[impulse, frame.columns.get_loc("atr_rel288")] = 1.3
    frame.iloc[impulse, frame.columns.get_loc("ret48")] = 0.02
    frame.iloc[impulse, frame.columns.get_loc("close_location")] = 0.8
    frame.iloc[impulse, frame.columns.get_loc("flow12")] = 0.01
    frame.iloc[reclaim, frame.columns.get_loc("close")] = 101.5
    frame.iloc[reclaim, frame.columns.get_loc("high")] = 102.5
    frame.iloc[reclaim, frame.columns.get_loc("low")] = 101.0
    frame.iloc[reclaim, frame.columns.get_loc("close_location")] = 0.75
    frame.iloc[reclaim, frame.columns.get_loc("flow12")] = 0.03
    return frame


def _config():
    return SimpleNamespace(
        symbol="SOL/USDT",
        timeframe="5m",
        strategy_mode="no_trade",
        research_paper_components=[COMPONENT],
    )


def test_h120_impulse_pullback_reclaim_emits_closed_candle_signal():
    decision = RegimeShadowCandidateStrategy(_config()).analyze(_frame())

    assert decision.signal == "LONG"
    assert decision.metadata["component"] == COMPONENT
    assert decision.metadata["candidate_id"] == "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120"
    assert decision.metadata["exit_bars"] == 120
    assert decision.metadata["break_even_rr"] == 1.5
    assert decision.metadata["trailing_activation_rr"] == 2.0
    assert decision.metadata["shadow_only"] is True
    assert decision.metadata["execution_allowed"] is False


def test_h120_blocks_without_fresh_open_interest_context():
    frame = _frame()
    frame.iloc[-1, frame.columns.get_loc("open_interest_ready")] = False
    decision = RegimeShadowCandidateStrategy(_config()).analyze(frame)

    assert decision.signal is None
    assert decision.reason == "shadow_block_open_interest_stale_or_missing"
    assert decision.metadata["component"] == COMPONENT
