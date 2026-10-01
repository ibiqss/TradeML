import numpy as np
import pandas as pd

from analysis.strategy_factory.liquidation_labeled_depth_recovery import (
    _sequence_signal,
    incremental_depth_test,
    signal_variants,
)


def _frame(rows=80):
    index = pd.date_range("2026-01-01", periods=rows, freq="h")
    frame = pd.DataFrame(index=index)
    frame["open"] = 100.0
    frame["high"] = 101.0
    frame["low"] = 99.0
    frame["close"] = 100.0
    frame["downside_depth_shock"] = False
    frame["depth_recovery_ok"] = False
    frame["spot_support_ok"] = False
    frame["rising_regime"] = True
    frame["book_depth_context_ready"] = True
    return frame


def test_sequence_signal_waits_for_later_reclaim():
    frame = _frame()
    frame.iloc[10, frame.columns.get_loc("downside_depth_shock")] = True
    frame.iloc[10, frame.columns.get_loc("high")] = 100.0
    frame.iloc[10, frame.columns.get_loc("low")] = 90.0
    frame.iloc[11, frame.columns.get_loc("close")] = 94.0
    frame.iloc[11, frame.columns.get_loc("depth_recovery_ok")] = True
    frame.iloc[11, frame.columns.get_loc("spot_support_ok")] = True
    frame.iloc[12, frame.columns.get_loc("close")] = 96.0
    frame.iloc[12, frame.columns.get_loc("depth_recovery_ok")] = True
    frame.iloc[12, frame.columns.get_loc("spot_support_ok")] = True
    signal = _sequence_signal(
        frame,
        require_depth=True,
        require_spot=True,
        require_rising_regime=True,
    )
    assert not bool(signal.iloc[10])
    assert not bool(signal.iloc[11])
    assert bool(signal.iloc[12])


def test_sequence_signal_expires_without_reclaim():
    frame = _frame()
    frame.iloc[10, frame.columns.get_loc("downside_depth_shock")] = True
    frame.iloc[10, frame.columns.get_loc("high")] = 110.0
    frame.iloc[10, frame.columns.get_loc("low")] = 90.0
    frame.loc[frame.index[11:17], "close"] = 99.0
    frame.loc[frame.index[11:17], "depth_recovery_ok"] = True
    frame.loc[frame.index[11:17], "spot_support_ok"] = True
    signal = _sequence_signal(
        frame,
        require_depth=True,
        require_spot=True,
        require_rising_regime=True,
    )
    assert not signal.any()


def test_signal_variants_are_nested_by_required_confirmation():
    frame = _frame()
    frame.iloc[10, frame.columns.get_loc("downside_depth_shock")] = True
    frame.iloc[10, frame.columns.get_loc("high")] = 100.0
    frame.iloc[10, frame.columns.get_loc("low")] = 90.0
    frame.iloc[11, frame.columns.get_loc("close")] = 96.0
    variants = signal_variants(frame)
    assert variants["reclaim_only"].sum() == 1
    assert variants["reclaim_plus_spot"].sum() == 0
    assert variants["reclaim_plus_depth"].sum() == 0
    assert variants["reclaim_plus_spot_depth"].sum() == 0


def test_incremental_depth_requires_both_groups():
    frame = _frame(120)
    frame["open"] = np.linspace(100, 110, len(frame))
    frame["close"] = frame["open"] * 1.001
    frame["depth_recovery_ok"] = False
    variants = {
        "reclaim_plus_spot": pd.Series(False, index=frame.index),
    }
    variants["reclaim_plus_spot"].iloc[10:15] = True
    result = incremental_depth_test(frame, variants, runs=10)
    assert result["status"] == "INSUFFICIENT_SAMPLE"
