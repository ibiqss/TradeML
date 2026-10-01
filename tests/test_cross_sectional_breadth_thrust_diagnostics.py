import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory import (
    cross_sectional_breadth_thrust_diagnostics as diagnostics,
)


def _market_frame(index, close=None):
    values = (
        np.asarray(close, dtype=float)
        if close is not None
        else np.linspace(100.0, 130.0, len(index))
    )
    return pd.DataFrame(
        {
            "open": values,
            "high": values * 1.01,
            "low": values * 0.99,
            "close": values,
            "quote_volume": np.linspace(1_000_000.0, 2_000_000.0, len(index)),
        },
        index=index,
    )


def _frames(periods=900):
    index = pd.date_range("2024-01-01", periods=periods, freq="h")
    symbols = tuple(dict.fromkeys((*diagnostics.TARGETS, *diagnostics.COHORT)))
    return {symbol: _market_frame(index) for symbol in symbols}


def _breadth_ready_frame(periods=100):
    index = pd.date_range("2024-01-01", periods=periods, freq="h")
    frame = _market_frame(index)
    frame["peer_breadth_prior24h_min"] = 0.40
    frame["peer_positive_return_breadth_24h"] = 0.80
    frame["peer_breadth_change_6h"] = 0.40
    frame["peer_median_return_24h"] = 0.02
    frame["peer_volume_participation_24h"] = 0.70
    frame["peer_availability"] = 1.00
    return frame


def test_target_price_does_not_change_target_excluded_event():
    frames = _frames()
    first = diagnostics.build_breadth_frame(frames, "SOL")
    first_event = diagnostics.build_raw_event(first)
    changed = {key: value.copy() for key, value in frames.items()}
    changed["SOL"]["close"] *= np.linspace(1.0, 5.0, len(changed["SOL"]))
    changed["SOL"]["quote_volume"] *= 100.0
    second = diagnostics.build_breadth_frame(changed, "SOL")
    second_event = diagnostics.build_raw_event(second)
    pd.testing.assert_series_equal(first_event, second_event)
    assert "SOL" not in first.attrs["peers"]


def test_raw_event_boundaries_are_inclusive_and_deterministic():
    frame = _breadth_ready_frame(3)
    event = diagnostics.build_raw_event(frame)
    assert event.tolist() == [True, True, True]
    frame.loc[frame.index[1], "peer_median_return_24h"] = 0.019999
    event = diagnostics.build_raw_event(frame)
    assert event.tolist() == [True, False, True]


def test_decluster_suppresses_next_48_bars():
    index = pd.date_range("2024-01-01", periods=100, freq="h")
    signal = pd.Series(False, index=index)
    signal.iloc[[0, 1, 48, 49, 98]] = True
    kept = diagnostics.decluster_signal(signal, bars=48)
    assert list(np.flatnonzero(kept.to_numpy())) == [0, 49, 98]


def test_forward_return_enters_at_next_open():
    index = pd.date_range("2024-01-01", periods=8, freq="h")
    frame = _market_frame(index, close=np.full(8, 100.0))
    frame["open"] = 100.0
    frame.loc[index[1], "open"] = 200.0
    frame.loc[index[3], "open"] = 220.0
    value = diagnostics._forward_return_bps(
        frame,
        2,
        total_cost_bps=0.0,
    ).loc[index[0]]
    assert value == pytest.approx(1000.0)


def test_trade_rule_exits_next_open_after_breadth_decay():
    index = pd.date_range("2024-01-01", periods=60, freq="h")
    frame = _market_frame(index, close=np.full(60, 100.0))
    frame["open"] = 100.0
    frame["peer_positive_return_breadth_24h"] = 0.80
    frame.loc[index[2], "peer_positive_return_breadth_24h"] = 0.40
    frame.loc[index[3], "open"] = 110.0
    returns = diagnostics._trade_rule_returns_bps(
        frame,
        horizon=8,
        total_cost_bps=0.0,
    )
    assert returns.loc[index[0]] == pytest.approx(1000.0)


def test_last_bar_change_does_not_change_past_events():
    frames = _frames(900)
    first = diagnostics.build_raw_event(
        diagnostics.build_breadth_frame(frames, "SOL")
    )
    changed = {key: value.copy() for key, value in frames.items()}
    for symbol in diagnostics.COHORT:
        changed[symbol].iloc[-1, changed[symbol].columns.get_loc("close")] *= 10.0
    second = diagnostics.build_raw_event(
        diagnostics.build_breadth_frame(changed, "SOL")
    )
    pd.testing.assert_series_equal(first.iloc[:-1], second.iloc[:-1])


def test_pooled_simultaneous_targets_count_as_one_macro_cluster():
    index = pd.date_range("2024-01-01", periods=120, freq="h")
    signals = {}
    for symbol in diagnostics.TARGETS:
        signal = pd.Series(False, index=index)
        signal.iloc[[10, 70]] = True
        signals[symbol] = signal
    pooled = diagnostics.pooled_macro_cluster_signal(signals)
    assert int(pooled.sum()) == 2


def test_shifted_control_preserves_count_away_from_boundaries():
    index = pd.date_range("2024-01-01", periods=300, freq="h")
    frame = _market_frame(index)
    frame["peer_positive_return_breadth_24h"] = 1.0
    signal = pd.Series(False, index=index)
    signal.iloc[[80, 150, 220]] = True
    controls = diagnostics.shifted_controls(frame, signal, horizon=8)
    assert all(row["events"] == 3 for row in controls.values())


def test_report_contract_is_research_only(monkeypatch):
    frames = _frames(1000)
    monkeypatch.setattr(diagnostics, "load_market_frames", lambda data_dir: frames)

    def fake_evaluate(loaded, target, random_runs):
        index = next(iter(loaded.values())).index
        signal = pd.Series(False, index=index)
        signal.iloc[100] = True
        return {
            "symbol": target,
            "decision": "INSUFFICIENT_SAMPLE_NO_BLUEPRINT",
            "gates": {},
            "_signal": signal,
        }

    monkeypatch.setattr(diagnostics, "evaluate_target", fake_evaluate)
    report = diagnostics.build_report(random_runs=1)
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["mechanism_contract"]["side"] == "LONG_ONLY"
    assert report["mechanism_contract"]["independent_from_short"] is True
    assert "strategy_candidate" not in report
