# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.probes.upper_trap_short_probe_lab import (  # noqa: E402
    UPPER_TRAP_VARIANTS,
    build_upper_trap_frame,
    classify_probe,
    generate_upper_trap_signals,
)


def _features(n: int = 140) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    out = pd.DataFrame(
        {
            "open": np.full(n, 105.0),
            "high": np.full(n, 110.0),
            "low": np.full(n, 100.0),
            "close": np.full(n, 105.0),
            "volume": np.full(n, 100.0),
            "rolling_high_50": np.full(n, 110.0),
            "rolling_low_50": np.full(n, 100.0),
            "vwap_z_96": np.zeros(n),
            "atr_14": np.full(n, 2.0),
            "atr_pct_rank_200": np.full(n, 0.4),
            "atr_regime_bucket": ["normal"] * n,
            "ema_50_slope_12_pct": np.zeros(n),
            "trend_regime_bucket": ["range"] * n,
            "range_expansion_ratio": np.full(n, 1.0),
            "rvol_20": np.full(n, 1.0),
            "rvol_bucket": ["normal"] * n,
            "close_location_pct": np.full(n, 0.5),
            "buy_absorption_score": np.zeros(n),
            "sell_absorption_score": np.zeros(n),
            "fake_breakout_up_score": np.zeros(n),
            "breakout_up_20": np.full(n, False),
        },
        index=idx,
    )
    out.index.name = "timestamp"
    return out


def test_build_upper_trap_frame_adds_context_columns():
    frame = build_upper_trap_frame(_features())

    assert "upper_trap_context_ok" in frame.columns
    assert "upper_trap_score" in frame.columns
    assert "session_label" in frame.columns


def test_core_upper_reject_absorption_produces_short():
    raw = _features()
    ts = raw.index[90]
    raw.loc[ts, ["open", "high", "low", "close", "close_location_pct", "buy_absorption_score"]] = [
        110.0,
        112.0,
        108.0,
        109.0,
        0.25,
        0.20,
    ]
    frame = build_upper_trap_frame(raw)

    signals = generate_upper_trap_signals(frame, "upper_reject_absorption_core", recent_days=None)

    assert signals.loc[ts] == "SHORT"
    assert set(signals.unique()) == {"SHORT"}


def test_failed_breakout_up_absorption_uses_fake_breakout_proxy():
    raw = _features()
    ts = raw.index[90]
    raw.loc[ts, ["fake_breakout_up_score", "close_location_pct", "buy_absorption_score", "vwap_z_96"]] = [
        1.0,
        0.35,
        0.12,
        0.8,
    ]
    frame = build_upper_trap_frame(raw)

    signals = generate_upper_trap_signals(frame, "failed_breakout_up_absorption", recent_days=None)

    assert signals.loc[ts] == "SHORT"


def test_hard_veto_blocks_extreme_volatility():
    raw = _features()
    ts = raw.index[90]
    raw.loc[ts, ["open", "high", "low", "close", "close_location_pct", "buy_absorption_score", "atr_regime_bucket"]] = [
        110.0,
        112.0,
        108.0,
        109.0,
        0.25,
        0.20,
        "extreme",
    ]
    frame = build_upper_trap_frame(raw)

    signals = generate_upper_trap_signals(frame, "upper_reject_absorption_core", recent_days=None)

    assert ts not in signals.index


def test_all_variants_generate_series():
    frame = build_upper_trap_frame(_features())

    for variant in UPPER_TRAP_VARIANTS:
        signals = generate_upper_trap_signals(frame, variant, recent_days=None)
        assert isinstance(signals, pd.Series)


def test_classification_for_research_more():
    label = classify_probe(
        {"total_trades": 35, "profit_factor": 1.12, "total_pnl_pct": 2.0},
        {"profit_factor": 1.0},
        35,
    )

    assert label == "UPPER_TRAP_WEAK_EDGE_RESEARCH_MORE"


def test_classification_rejects_bad_probe():
    label = classify_probe(
        {"total_trades": 40, "profit_factor": 0.8, "total_pnl_pct": -2.0},
        {"profit_factor": 0.7},
        40,
    )

    assert label == "NO_UPPER_TRAP_EDGE"
