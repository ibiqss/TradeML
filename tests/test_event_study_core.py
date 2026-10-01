import numpy as np
import pandas as pd

from analysis.strategy_factory.event_study_core import (
    EventStudyConfig,
    dynamic_cost_bps,
    dynamic_cost_components,
    event_index,
    non_overlapping_event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
)


def _frame():
    idx = pd.date_range("2026-01-01", periods=40, freq="h")
    return pd.DataFrame(
        {
            "open": np.linspace(100.0, 120.0, len(idx)),
            "high": np.linspace(101.0, 121.0, len(idx)),
            "low": np.linspace(99.0, 119.0, len(idx)),
            "close": np.linspace(100.5, 120.5, len(idx)),
            "range": 2.0,
            "rvol20": 1.0,
            "agg_trade_quote_volume": 1_000_000.0,
            "agg_large_buy_quote_50k": 50_000.0,
            "agg_large_sell_quote_50k": 60_000.0,
            "large_delta_ratio_10k": -0.05,
        },
        index=idx,
    )


def test_event_index_keeps_last_event_with_full_horizon():
    frame = _frame()
    signal = pd.Series(True, index=frame.index)
    events = event_index(frame, signal, horizon=4)
    assert len(events) == len(frame) - 4
    assert events.max() == frame.index[-5]


def test_non_overlapping_event_index_uses_row_positions():
    frame = _frame()
    signal = pd.Series(False, index=frame.index)
    signal.iloc[[1, 2, 5, 6, 10]] = True
    events = non_overlapping_event_index(frame, signal, horizon=4)
    assert list(events) == [frame.index[1], frame.index[6]]


def test_dynamic_cost_is_event_dependent_and_bounded():
    frame = _frame()
    costs = dynamic_cost_bps(frame, horizon=4)
    assert costs.min() >= 18.0
    assert costs.max() <= 80.0
    assert costs.notna().all()


def test_dynamic_cost_components_reconcile_to_bounded_cost():
    frame = _frame()
    components = dynamic_cost_components(frame, horizon=4)
    costs = dynamic_cost_bps(frame, horizon=4)

    assert {"one_side_bps", "exit_side_bps", "bounded_round_trip_bps"}.issubset(components.columns)
    assert components["bounded_round_trip_bps"].equals(costs)
    assert (components["bounded_round_trip_bps"] >= 18.0).all()
    assert (components["bounded_round_trip_bps"] <= 80.0).all()


def test_pnl_for_events_uses_side_direction_and_cost():
    frame = _frame()
    events = frame.index[:5]
    long_cfg = EventStudyConfig(horizon=4, side="LONG", cost_model="fixed20")
    short_cfg = EventStudyConfig(horizon=4, side="SHORT", cost_model="fixed20")
    long_pnl = pnl_for_events(frame, events, long_cfg)
    short_pnl = pnl_for_events(frame, events, short_cfg)
    assert (long_pnl > 0).all()
    assert (short_pnl < 0).all()


def test_controls_preserve_trade_count_shape():
    frame = _frame()
    signal = pd.Series(False, index=frame.index)
    signal.iloc[5:15] = True
    cfg = EventStudyConfig(horizon=4, side="LONG", cost_model="fixed20", random_runs=10)
    shifted = shifted_controls(frame, signal, cfg)
    randoms = random_controls(frame, signal, cfg)
    assert set(shifted) == {str(x) for x in cfg.shift_bars}
    assert randoms["same_trade_count"] == 10
    assert randoms["runs"] == 10


def test_summarize_pnl_profit_factor_and_drawdown():
    summary = summarize_pnl(np.array([10.0, -5.0, 20.0]))
    assert summary["trades"] == 3
    assert summary["profit_factor"] == 6.0
    assert summary["max_drawdown_bps"] == 5.0


def test_summarize_pnl_counts_first_loss_against_starting_equity():
    summary = summarize_pnl(np.array([-5.0, 10.0]))
    assert summary["max_drawdown_bps"] == 5.0
