from types import SimpleNamespace

import pandas as pd

from live_trading.strategies import RegimeShadowCandidateStrategy


COMPONENT = "sideways_short::upper_failed_auction_flow_confirm::1h::h24"


def _frame(rows: int = 230) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=rows, freq="h")
    frame = pd.DataFrame(
        {
            "open": 100.0,
            "high": 100.0,
            "low": 99.0,
            "close": 99.5,
            "volume": 1000.0,
            "atr": 1.0,
            "sideways_lowvol": True,
            "high48_prev": 100.0,
            "close_location": 0.5,
            "z48": 0.0,
            "flow_delta": 0.1,
        },
        index=index,
    )
    setup = rows - 2
    frame.iloc[setup, frame.columns.get_loc("high")] = 102.0
    frame.iloc[setup, frame.columns.get_loc("close")] = 99.0
    frame.iloc[setup, frame.columns.get_loc("close_location")] = 0.30
    frame.iloc[setup, frame.columns.get_loc("z48")] = 0.80
    return frame


def test_upper_failed_auction_waits_for_next_closed_flow_confirmation():
    config = SimpleNamespace(
        symbol="BTC/USDT",
        timeframe="1h",
        strategy_mode="no_trade",
        research_paper_components=[COMPONENT],
    )
    decision = RegimeShadowCandidateStrategy(config).analyze(_frame())

    assert decision.signal == "SHORT"
    assert decision.metadata["component"] == COMPONENT
    assert decision.metadata["candidate_id"] == "SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48"
    assert decision.metadata["exit_bars"] == 48
    assert decision.metadata["context_fresh"] is True
    assert decision.metadata["shadow_only"] is True
    assert decision.metadata["execution_allowed"] is False


def test_bundle_component_selection_does_not_fall_through_to_other_sleeves():
    frame = _frame()
    # A coincident old-sleeve setup must not pre-empt the selected bundle.
    frame["position20"] = 0.9
    frame["range_expansion"] = 0.5
    frame["session"] = "US"
    config = SimpleNamespace(
        symbol="BTC/USDT",
        timeframe="1h",
        strategy_mode="no_trade",
        research_paper_components=[COMPONENT],
    )
    decision = RegimeShadowCandidateStrategy(config).analyze(frame)

    assert decision.metadata["component"] == COMPONENT
