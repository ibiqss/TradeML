# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.probes.range_scalping_probe_lab import (  # noqa: E402
    RANGE_VARIANTS,
    build_range_frame,
    generate_range_signals,
)
from analysis.probes.decision_stack_backtest import run_signal_backtest  # noqa: E402


def _features(n: int = 120) -> pd.DataFrame:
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
            "vwap_96": np.full(n, 105.0),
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
        },
        index=idx,
    )
    out.index.name = "timestamp"
    return out


def test_previous_day_levels_use_only_completed_prior_day():
    raw = _features(192)
    raw.index = pd.date_range("2026-01-01", periods=192, freq="15min")
    raw.loc["2026-01-01", "high"] = 120.0
    raw.loc["2026-01-01", "low"] = 90.0
    raw.loc["2026-01-02", "high"] = 130.0
    raw.loc["2026-01-02", "low"] = 80.0

    frame = build_range_frame(raw)

    assert pd.isna(frame.loc[pd.Timestamp("2026-01-01 12:00:00"), "prev_day_high"])
    assert frame.loc[pd.Timestamp("2026-01-02 00:00:00"), "prev_day_high"] == pytest.approx(120.0)
    assert frame.loc[pd.Timestamp("2026-01-02 23:45:00"), "prev_day_low"] == pytest.approx(90.0)


def test_lower_band_sweep_reclaim_produces_long():
    raw = _features()
    ts = raw.index[80]
    raw.loc[ts, ["open", "high", "low", "close", "close_location_pct", "vwap_z_96"]] = [100.5, 102.0, 98.0, 101.0, 0.75, -1.2]

    frame = build_range_frame(raw)
    signals = generate_range_signals(frame, "range_reclaim_core")

    assert signals.loc[ts] == "LONG"


def test_upper_band_sweep_reject_produces_short():
    raw = _features()
    ts = raw.index[80]
    raw.loc[ts, ["open", "high", "low", "close", "close_location_pct", "vwap_z_96"]] = [110.5, 112.0, 108.0, 109.0, 0.25, 1.2]

    frame = build_range_frame(raw)
    signals = generate_range_signals(frame, "range_reclaim_core")

    assert signals.loc[ts] == "SHORT"


def test_band_touch_without_reclaim_does_not_signal():
    raw = _features()
    ts = raw.index[80]
    raw.loc[ts, ["open", "high", "low", "close", "close_location_pct"]] = [99.5, 100.0, 98.0, 99.0, 0.50]

    frame = build_range_frame(raw)
    signals = generate_range_signals(frame, "range_reclaim_core")

    assert ts not in signals.index


def test_range_breakout_veto_blocks_signal():
    raw = _features()
    ts = raw.index[80]
    raw.loc[ts, ["open", "high", "low", "close", "close_location_pct", "range_expansion_ratio"]] = [100.5, 102.0, 98.0, 101.0, 0.75, 1.8]

    frame = build_range_frame(raw)
    signals = generate_range_signals(frame, "range_reclaim_core")

    assert frame.loc[ts, "range_breakout_veto"]
    assert ts not in signals.index


def test_rvol_surge_blocks_range_signal():
    raw = _features()
    ts = raw.index[80]
    raw.loc[ts, ["open", "high", "low", "close", "close_location_pct", "rvol_bucket"]] = [100.5, 102.0, 98.0, 101.0, 0.75, "surge"]

    frame = build_range_frame(raw)
    signals = generate_range_signals(frame, "range_reclaim_core")

    assert frame.loc[ts, "range_breakout_veto"]
    assert ts not in signals.index


def test_all_planned_variants_are_available():
    frame = build_range_frame(_features())

    for variant in RANGE_VARIANTS:
        signals = generate_range_signals(frame, variant)
        assert isinstance(signals, pd.Series)


def test_signal_timestamp_enters_next_bar_open_contract():
    df = _features(90)
    signal_ts = df.index[70]
    signals = pd.Series(["LONG"], index=[signal_ts])
    bt_df = df[["open", "high", "low", "close", "volume", "atr_14"]].rename(columns={"atr_14": "atr"})
    bt_df.loc[df.index[71], ["open", "high", "low", "close"]] = [100.0, 104.0, 99.0, 103.0]

    result = run_signal_backtest(
        bt_df,
        signals,
        {"hard_stop_loss_atr": 1.0, "tp_atr_mult": 1.0, "max_bars": 4, "trailing_activation_atr": 999.0},
        risk_per_trade=0.005,
    )

    assert "error" not in result
    assert pd.Timestamp(result["trades"].iloc[0]["entry_time"]) == df.index[71]


def test_last_bar_change_does_not_rewrite_past_signals():
    raw = _features()
    ts = raw.index[80]
    raw.loc[ts, ["open", "high", "low", "close", "close_location_pct"]] = [100.5, 102.0, 98.0, 101.0, 0.75]
    first = generate_range_signals(build_range_frame(raw), "range_reclaim_core")

    changed = raw.copy()
    changed.iloc[-1, changed.columns.get_loc("close")] = 150.0
    second = generate_range_signals(build_range_frame(changed), "range_reclaim_core")

    pd.testing.assert_series_equal(first.loc[first.index < changed.index[-1]], second.loc[second.index < changed.index[-1]])
