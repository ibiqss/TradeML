from types import SimpleNamespace

import pandas as pd

from live_trading.strategies import RegimeShadowCandidateStrategy


COMPONENT = "high_vol_long::sweep_flip_confirm::5m::h96"


def _frame(rows: int = 230) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=rows, freq="5min")
    frame = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "atr": 1.0,
            "atr_rel288": 1.3,
            "ret48": -0.02,
            "low48_prev": 100.0,
            "close_location": 0.7,
            "flow12": 0.01,
            "flow_flip_up": False,
            "oi48": -0.01,
            "open_interest_ready": True,
        },
        index=index,
    )
    setup = rows - 2
    frame.iloc[setup, frame.columns.get_loc("low")] = 98.0
    frame.iloc[setup, frame.columns.get_loc("close")] = 100.5
    frame.iloc[setup, frame.columns.get_loc("close_location")] = 0.75
    frame.iloc[setup, frame.columns.get_loc("flow12")] = 0.03
    frame.iloc[setup, frame.columns.get_loc("flow_flip_up")] = True
    frame.iloc[-1, frame.columns.get_loc("flow12")] = 0.005
    return frame


def test_sweep_flip_confirm_waits_for_next_closed_flow_bar():
    config = SimpleNamespace(
        symbol="SOL/USDT",
        timeframe="5m",
        strategy_mode="no_trade",
        research_paper_components=[COMPONENT],
    )
    decision = RegimeShadowCandidateStrategy(config).analyze(_frame())

    assert decision.signal == "LONG"
    assert decision.metadata["component"] == COMPONENT
    assert decision.metadata["candidate_id"] == "HIGH_VOL_LONG_SWEEP_FLIP_CONFIRM_5M_H96"
    assert decision.metadata["exit_bars"] == 96
    assert decision.metadata["variant"] == "liquidation_sweep_next_bar_flow_persistence"
    assert decision.metadata["shadow_only"] is True
    assert decision.metadata["execution_allowed"] is False


def test_sweep_flip_confirm_blocks_when_confirmation_flow_turns_negative():
    frame = _frame()
    frame.iloc[-1, frame.columns.get_loc("flow12")] = -0.001
    config = SimpleNamespace(
        symbol="SOL/USDT",
        timeframe="5m",
        strategy_mode="no_trade",
        research_paper_components=[COMPONENT],
    )
    decision = RegimeShadowCandidateStrategy(config).analyze(frame)

    assert decision.signal is None
    assert decision.metadata["component"] == COMPONENT
