# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.probes.range_box_limit_probe_lab import (  # noqa: E402
    PROFILES,
    VARIANTS,
    build_range_box_frame,
    classify_range_box,
    generate_range_box_intents,
    simulate_range_box_trades,
    summarize_trades,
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


def test_range_box_frame_adds_quality_columns():
    frame = build_range_box_frame(_features())

    assert "range_box_quality_ok" in frame.columns
    assert "range_box_height_atr_50" in frame.columns
    assert "near_lower_edge" in frame.columns
    assert "near_upper_edge" in frame.columns


def test_lower_edge_generates_long_intent_only_variant():
    raw = _features()
    ts = raw.index[90]
    raw.loc[ts, "close"] = 102.0
    raw.loc[ts, "close_location_pct"] = 0.7
    frame = build_range_box_frame(raw)

    intents = generate_range_box_intents(frame, "lower_edge_long_only", recent_days=None)

    assert not intents.empty
    assert set(intents["side"]) == {"LONG"}
    assert ts in set(intents["signal_time"])


def test_upper_edge_generates_short_intent_only_variant():
    raw = _features()
    ts = raw.index[90]
    raw.loc[ts, "close"] = 108.0
    raw.loc[ts, "close_location_pct"] = 0.3
    frame = build_range_box_frame(raw)

    intents = generate_range_box_intents(frame, "upper_edge_short_only", recent_days=None)

    assert not intents.empty
    assert set(intents["side"]) == {"SHORT"}
    assert ts in set(intents["signal_time"])


def test_limit_fill_enters_after_signal_and_hits_target():
    market = _features(110)
    signal_time = market.index[80]
    intent = pd.DataFrame(
        [
            {
                "signal_time": signal_time,
                "side": "LONG",
                "box_low": 100.0,
                "box_high": 110.0,
                "box_mid": 105.0,
                "vwap_96": 105.0,
                "atr": 2.0,
                "session_label": "europe",
                "band_position_50": 0.1,
                "buy_absorption_score": 0.0,
                "sell_absorption_score": 0.1,
            }
        ]
    )
    market.loc[market.index[81], ["low", "high", "close"]] = [100.0, 102.0, 101.0]
    market.loc[market.index[82], ["low", "high", "close"]] = [101.0, 106.0, 105.0]

    trades = simulate_range_box_trades(market, intent, PROFILES["mid_snap_12"])

    filled = trades.loc[trades["status"].eq("FILLED")].iloc[0]
    assert pd.Timestamp(filled["entry_time"]) == market.index[81]
    assert filled["reason"] == "TARGET"
    assert filled["net_return_pct"] > 0


def test_unfilled_limit_is_reported_without_trade_fill():
    market = _features(110)
    intent = pd.DataFrame(
        [
            {
                "signal_time": market.index[80],
                "side": "SHORT",
                "box_low": 100.0,
                "box_high": 110.0,
                "box_mid": 105.0,
                "vwap_96": 105.0,
                "atr": 2.0,
                "session_label": "us",
                "band_position_50": 0.9,
                "buy_absorption_score": 0.1,
                "sell_absorption_score": 0.0,
            }
        ]
    )
    market.loc[market.index[81] : market.index[84], "high"] = 108.0

    trades = simulate_range_box_trades(market, intent, PROFILES["mid_snap_12"])

    assert trades.iloc[0]["status"] == "NOT_FILLED"
    assert summarize_trades(trades)["status"] == "NO_FILLS"


def test_summary_classifies_weak_edge():
    label = classify_range_box({"filled_trades": 35, "profit_factor": 1.1, "total_net_return_pct_sum": 2.0})

    assert label == "RANGE_BOX_WEAK_EDGE_RESEARCH_MORE"


def test_summary_classifies_no_edge():
    label = classify_range_box({"filled_trades": 35, "profit_factor": 0.8, "total_net_return_pct_sum": -2.0})

    assert label == "NO_RANGE_BOX_EDGE"


def test_all_range_box_variants_generate_intent_frames():
    frame = build_range_box_frame(_features())

    for variant in VARIANTS:
        intents = generate_range_box_intents(frame, variant, recent_days=None)
        assert isinstance(intents, pd.DataFrame)
