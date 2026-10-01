import pandas as pd

from analysis.strategy_factory.single_family_research import (
    HOLDOUT_DAYS,
    VALIDATION_DAYS,
    _partition,
    _preholdout_windows,
    variant_grid,
    _confirmed_indices,
)
from analysis.strategy_factory.research_experiment import normalize_frame


def test_family_grid_contains_explicit_latency_and_exit_families():
    variants = variant_grid()
    assert any(item.latency_bars == 0 for item in variants)
    assert any(item.latency_bars == 4 for item in variants)
    assert any(item.retrace_fraction is not None for item in variants)
    assert any(item.stop_atr_mult is not None for item in variants)


def test_family_partition_keeps_holdout_out_of_selection_windows():
    end = pd.Timestamp("2026-08-11T18:00:00Z")
    rows = [
        {"signal_time": (end - pd.Timedelta(days=days)).isoformat()}
        for days in (30, 150, 270, 390)
    ]
    parts = _partition(rows, end)
    assert len(parts["holdout"]) == 1
    assert len(parts["validation_recent"]) == 1
    assert len(parts["validation_prior"]) == 1
    assert len(parts["train"]) == 1
    assert HOLDOUT_DAYS == VALIDATION_DAYS == 120


def test_confirmation_timing_creates_a_new_causal_signal_candle():
    index = pd.date_range("2026-01-01", periods=6, freq="1h", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [100, 100, 102, 103, 104, 105],
            "high": [101, 101, 103, 104, 105, 106],
            "low": [99, 99, 101.5, 102, 103, 104],
            "close": [100, 102, 103, 104, 105, 106],
            "low20_prev": [101] * 6,
            "low50_prev": [101] * 6,
            "prev_low": [101] * 6,
            "regime_id": ["SIDEWAYS_LOWVOL"] * 6,
        },
        index=index,
    )
    frame = normalize_frame(frame, timeframe="1h")
    frame.attrs["timeframe"] = "1h"
    assert _confirmed_indices(frame, [1], 1) == [2]


def test_preholdout_windows_are_chronological_and_exclude_holdout():
    end = pd.Timestamp("2026-08-11T18:00:00Z")
    rows = [{"signal_time": (end - pd.Timedelta(days=days)).isoformat()} for days in (30, 150, 210, 270, 330, 390, 450)]
    windows = _preholdout_windows(rows, end)
    assert len(windows) == 6
    assert all(pd.Timestamp(row["signal_time"]) < end - pd.Timedelta(days=120) for window in windows for row in window)
