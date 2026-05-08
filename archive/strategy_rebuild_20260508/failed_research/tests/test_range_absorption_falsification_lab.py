# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.probes.range_absorption_falsification_lab import (  # noqa: E402
    add_session_label,
    build_absorption_short_signals,
    build_random_controls,
    build_shifted_controls,
    classify_falsification,
)


def _frame(n: int = 120) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    out = pd.DataFrame(
        {
            "open": np.full(n, 105.0),
            "high": np.full(n, 110.0),
            "low": np.full(n, 100.0),
            "close": np.full(n, 105.0),
            "volume": np.full(n, 100.0),
            "range_regime_v1": np.full(n, True),
            "range_breakout_veto": np.full(n, False),
            "upper_band_reject": np.full(n, False),
            "band_position_50": np.full(n, 0.5),
            "close_location_pct": np.full(n, 0.5),
            "buy_absorption_score": np.zeros(n),
            "session_label": ["asia"] * n,
        },
        index=idx,
    )
    out.index.name = "timestamp"
    return out


def test_absorption_short_signal_is_short_only():
    frame = _frame()
    ts = frame.index[80]
    frame.loc[ts, ["upper_band_reject", "band_position_50", "close_location_pct", "buy_absorption_score"]] = [
        True,
        0.82,
        0.25,
        0.20,
    ]

    signals = build_absorption_short_signals(frame, absorption_threshold=0.15, recent_days=None)

    assert signals.loc[ts] == "SHORT"
    assert set(signals.unique()) == {"SHORT"}


def test_loose_threshold_includes_more_or_equal_signals_than_strict():
    frame = _frame()
    for i, score in [(70, 0.16), (80, 0.30)]:
        frame.loc[frame.index[i], ["upper_band_reject", "band_position_50", "close_location_pct", "buy_absorption_score"]] = [
            True,
            0.80,
            0.30,
            score,
        ]

    loose = build_absorption_short_signals(frame, absorption_threshold=0.15, recent_days=None)
    strict = build_absorption_short_signals(frame, absorption_threshold=0.25, recent_days=None)

    assert len(loose) >= len(strict)
    assert len(loose) == 2
    assert len(strict) == 1


def test_shifted_controls_preserve_side_and_do_not_increase_count():
    frame = _frame()
    signals = pd.Series(["SHORT", "SHORT"], index=[frame.index[10], frame.index[-2]], dtype=object)

    controls = build_shifted_controls(frame, signals, shifts=(1, 4))

    assert set(controls) == {"shift_plus_1", "shift_plus_4"}
    assert len(controls["shift_plus_1"]) <= len(signals)
    assert set(controls["shift_plus_1"].unique()) == {"SHORT"}
    assert len(controls["shift_plus_4"]) < len(signals)


def test_random_controls_are_seed_deterministic_and_same_count():
    frame = add_session_label(_frame())
    signals = pd.Series(["SHORT", "SHORT", "SHORT"], index=[frame.index[10], frame.index[20], frame.index[30]], dtype=object)

    first = build_random_controls(frame, signals, runs=3, seed=7, recent_days=None, match_session=False)
    second = build_random_controls(frame, signals, runs=3, seed=7, recent_days=None, match_session=False)

    for left, right in zip(first["runs"], second["runs"]):
        pd.testing.assert_series_equal(left["signals"], right["signals"])
        assert len(left["signals"]) == len(signals)


def test_session_labels_are_deterministic():
    frame = pd.DataFrame(index=pd.to_datetime(["2026-01-01 01:00", "2026-01-01 09:00", "2026-01-01 18:00"]))

    labeled = add_session_label(frame)

    assert labeled["session_label"].tolist() == ["asia", "europe", "us"]


def test_classification_marks_small_positive_edge_as_insufficient_interesting():
    label = classify_falsification(
        {"total_trades": 10, "profit_factor": 2.0, "total_pnl_pct": 1.0},
        {"profit_factor": 1.1},
        {"profit_factor_p90": 1.5},
        {"profit_factor": {"p75": 1.2, "p90": 1.6}},
        {"profit_factor": {"p75": 1.1, "p90": 1.4}},
    )

    assert label == "INSUFFICIENT_SAMPLE_BUT_INTERESTING"


def test_classification_kills_negative_base():
    label = classify_falsification(
        {"total_trades": 40, "profit_factor": 0.9, "total_pnl_pct": -1.0},
        {"profit_factor": 0.8},
        {"profit_factor_p90": 1.2},
        {"profit_factor": {"p75": 1.1, "p90": 1.3}},
        {"profit_factor": {"p75": 1.0, "p90": 1.2}},
    )

    assert label == "KILL_MICRO_EDGE"
