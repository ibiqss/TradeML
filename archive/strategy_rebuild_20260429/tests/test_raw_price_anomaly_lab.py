# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import analysis.raw_price_anomaly_lab as lab  # noqa: E402


def _base_features(n: int = 80) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    close = np.linspace(100.0, 104.0, n)
    frame = pd.DataFrame(
        {
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": np.full(n, 100.0),
            "close_location_pct": np.full(n, 0.50),
            "atr_pct_rank_200": np.full(n, 0.50),
            "range_expansion_ratio": np.full(n, 1.00),
            "rvol_20": np.full(n, 1.00),
            "market_type": "range",
            "volatility_bucket": "normal",
            "mtf_trend_alignment": "neutral",
            "mtf_no_trade": False,
            "btc_trend": "range",
            "btc_vol_rank": np.full(n, 0.50),
            "corr_btc_96": np.full(n, 0.50),
            "btc_vol_rank_bucket": "normal",
            "corr_btc_96_bucket": "mid_corr",
            "price_vs_vwap_96_pct": np.full(n, 0.0),
        },
        index=idx,
    )
    return frame


def test_bullish_liquidity_sweep_reclaim_signals_on_reclaim_candle():
    features = _base_features(40)
    features[["high", "low", "close"]] = [101.0, 99.0, 100.0]
    features.iloc[10, features.columns.get_loc("low")] = 97.0
    features.iloc[10, features.columns.get_loc("close")] = 98.5
    features.iloc[10, features.columns.get_loc("close_location_pct")] = 0.35
    features.iloc[11, features.columns.get_loc("low")] = 98.2
    features.iloc[11, features.columns.get_loc("close")] = 100.2
    features.iloc[11, features.columns.get_loc("close_location_pct")] = 0.70

    signals = lab.detect_liquidity_sweep_reclaim(features, lookback=5, reclaim_bars=3)

    assert pd.isna(signals.iloc[10])
    assert signals.iloc[11] == "LONG"


def test_bearish_liquidity_sweep_reclaim_produces_short():
    features = _base_features(40)
    features[["high", "low", "close"]] = [101.0, 99.0, 100.0]
    features.iloc[10, features.columns.get_loc("high")] = 103.0
    features.iloc[10, features.columns.get_loc("close")] = 101.5
    features.iloc[10, features.columns.get_loc("close_location_pct")] = 0.70
    features.iloc[11, features.columns.get_loc("high")] = 101.2
    features.iloc[11, features.columns.get_loc("close")] = 100.0
    features.iloc[11, features.columns.get_loc("close_location_pct")] = 0.30

    signals = lab.detect_liquidity_sweep_reclaim(features, lookback=5, reclaim_bars=3)

    assert pd.isna(signals.iloc[10])
    assert signals.iloc[11] == "SHORT"


def test_compression_then_up_expansion_produces_long():
    features = _base_features(40)
    features[["high", "low", "close"]] = [101.0, 99.0, 100.0]
    features.loc[features.index[10:16], "atr_pct_rank_200"] = 0.10
    features.loc[features.index[10:16], "range_expansion_ratio"] = 0.70
    features.loc[features.index[10:16], "rvol_20"] = 0.70
    features.loc[features.index[16], "close"] = 102.0
    features.loc[features.index[16], "high"] = 102.2
    features.loc[features.index[16], "range_expansion_ratio"] = 1.40

    signals = lab.detect_volatility_compression_expansion(features, expansion_bars=8)

    assert signals.iloc[16] == "LONG"


def test_compression_then_down_expansion_produces_short():
    features = _base_features(40)
    features[["high", "low", "close"]] = [101.0, 99.0, 100.0]
    features.loc[features.index[10:16], "atr_pct_rank_200"] = 0.10
    features.loc[features.index[10:16], "range_expansion_ratio"] = 0.70
    features.loc[features.index[10:16], "rvol_20"] = 0.70
    features.loc[features.index[16], "close"] = 98.0
    features.loc[features.index[16], "low"] = 97.8
    features.loc[features.index[16], "range_expansion_ratio"] = 1.40

    signals = lab.detect_volatility_compression_expansion(features, expansion_bars=8)

    assert signals.iloc[16] == "SHORT"


def test_no_compression_means_no_expansion_signal():
    features = _base_features(40)
    features.loc[features.index[16], "close"] = 110.0
    features.loc[features.index[16], "range_expansion_ratio"] = 2.0

    signals = lab.detect_volatility_compression_expansion(features, expansion_bars=8)

    assert signals.dropna().empty


def test_btc_beta_reaction_long_and_short_are_deterministic():
    features = _base_features(60)
    for col in ["btc_ret_4", "btc_ret_8", "sol_vs_btc_rs_96"]:
        features[col] = 0.0
    features["btc_vol_rank"] = 0.80
    features["corr_btc_96"] = 0.50
    features.loc[features.index[25], ["btc_ret_4", "btc_ret_8", "sol_vs_btc_rs_96", "close_location_pct"]] = [0.005, 0.007, -0.01, 0.70]
    features.loc[features.index[40], ["btc_ret_4", "btc_ret_8", "sol_vs_btc_rs_96", "close_location_pct"]] = [-0.005, -0.007, -0.02, 0.20]

    signals = lab.detect_btc_beta_reaction(features)

    assert signals.iloc[25] == "LONG"
    assert signals.iloc[40] == "SHORT"


def test_last_bar_change_does_not_change_prior_anomaly_signals():
    features = _base_features(60)
    features[["high", "low", "close"]] = [101.0, 99.0, 100.0]
    features.iloc[20, features.columns.get_loc("low")] = 97.0
    features.iloc[21, features.columns.get_loc("close")] = 100.2
    features.iloc[21, features.columns.get_loc("close_location_pct")] = 0.70
    baseline = lab.detect_liquidity_sweep_reclaim(features, lookback=5, reclaim_bars=3)
    changed = features.copy()
    changed.iloc[-1, changed.columns.get_loc("low")] = 1.0
    changed.iloc[-1, changed.columns.get_loc("close")] = 200.0
    after = lab.detect_liquidity_sweep_reclaim(changed, lookback=5, reclaim_bars=3)

    pd.testing.assert_series_equal(baseline.iloc[:-1], after.iloc[:-1])


def test_path_quality_uses_next_bar_open_contract():
    df = _base_features(30)[["open", "high", "low", "close", "volume"]].copy()
    df.iloc[11, df.columns.get_loc("open")] = 100.0
    df.iloc[15, df.columns.get_loc("close")] = 104.0
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[10] = "LONG"

    out = lab.evaluate_anomaly_path_quality(df, _base_features(30), signals, horizons=(4,))
    event = out["events"].iloc[0]

    assert out["contract"]["entry"] == "next_bar_open"
    assert event["entry_price"] == pytest.approx(100.0)
    assert event["forward_bps_4"] == pytest.approx(400.0)


def test_null_baseline_is_deterministic_with_seed():
    df = _base_features(120)[["open", "high", "low", "close", "volume"]].copy()
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[[10, 20, 30]] = "LONG"
    signals.iloc[[40, 50]] = "SHORT"

    a = lab.run_null_baselines(df, signals, seed=9, null_runs=5, features=_base_features(120), horizons=(4,))
    b = lab.run_null_baselines(df, signals, seed=9, null_runs=5, features=_base_features(120), horizons=(4,))

    assert a["sample"] == 5
    assert a["side_counts"] == {"LONG": 3, "SHORT": 2}
    assert a["distribution"] == b["distribution"]


def test_build_report_contains_three_research_only_anomaly_families(monkeypatch):
    df = _base_features(100)[["open", "high", "low", "close", "volume"]].copy()
    features = _base_features(100)
    signals = pd.Series(np.nan, index=df.index, dtype=object)
    signals.iloc[[10, 20, 30, 40, 50]] = "LONG"

    monkeypatch.setattr(lab, "load_historical_ohlcv", lambda *args, **kwargs: df)
    monkeypatch.setattr(lab, "build_anomaly_frame", lambda *args, **kwargs: features)
    monkeypatch.setattr(
        lab,
        "_signal_sets",
        lambda features: {
            "liquidity_sweep_reclaim": signals,
            "volatility_compression_expansion": signals,
            "btc_beta_reaction": signals,
        },
    )

    report = lab.build_report("SOL", "data/historical", null_runs=5)

    assert report["schema_version"] == "raw_price_anomaly_lab_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["legacy_combo_scope"] is False
    assert {row["name"] for row in report["anomaly_families"]} == set(lab.ANOMALY_FAMILIES)
