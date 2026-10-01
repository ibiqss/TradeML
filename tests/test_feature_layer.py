# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.feature_layer import (  # noqa: E402
    REQUIRED_FEATURE_COLUMNS,
    build_feature_frame,
    build_feature_readiness_report,
)
from data.historical_loader import load_historical_ohlcv  # noqa: E402


def _canonical_df(n: int = 260) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="1h")
    close = np.linspace(100.0, 120.0, n)
    volume = np.linspace(100.0, 200.0, n)
    taker_buy = volume * 0.6
    quote_volume = volume * close
    taker_buy_quote = quote_volume * 0.6
    return pd.DataFrame(
        {
            "timestamp": idx,
            "open": close - 0.2,
            "high": close + 0.8,
            "low": close - 0.8,
            "close": close,
            "volume": volume,
            "quote_volume": quote_volume,
            "num_trades": np.linspace(50, 120, n),
            "taker_buy_volume": taker_buy,
            "taker_sell_volume": volume - taker_buy,
            "taker_buy_quote_volume": taker_buy_quote,
            "taker_sell_quote_volume": quote_volume - taker_buy_quote,
            "taker_buy_ratio": taker_buy / volume,
            "delta_volume": taker_buy - (volume - taker_buy),
            "delta_ratio": (taker_buy - (volume - taker_buy)) / volume,
        }
    )


def test_feature_frame_adds_planned_feature_groups_without_mutating_raw_columns():
    raw = _canonical_df()
    before = raw.copy(deep=True)
    out = build_feature_frame(raw)

    for col in [
        "vwap_96",
        "vwap_dev_pct_96",
        "vwap_z_96",
        "rolling_high_50",
        "overextension_up_pct_50",
        "cvd_window_96",
        "cvd_slope_12",
        "delta_ratio_sma_20",
        "taker_buy_ratio_z_96",
        "rvol_20",
        "quote_rvol_20",
        "num_trades_rvol_20",
        "atr_14",
        "atr_pct_14",
        "atr_pct_rank_200",
        "body_pct",
        "close_location_pct",
        "participation_score",
        "buy_pressure_z_96",
        "sell_pressure_z_96",
        "flow_strength",
        "buy_absorption_score",
        "sell_absorption_score",
        "breakout_participation_score",
        "vwap_z_bucket",
        "delta_ratio_bucket",
        "rvol_bucket",
        "atr_regime_bucket",
        "overextension_bucket",
        "taker_buy_ratio_bucket",
        "participation_bucket",
        "flow_strength_bucket",
        "buy_absorption_bucket",
        "sell_absorption_bucket",
        "breakout_quality_bucket",
        "cvd_divergence_bucket",
    ]:
        assert col in out.columns

    assert out["close"].iloc[-1] == pytest.approx(raw["close"].iloc[-1])
    assert out.index.name == "timestamp"
    pd.testing.assert_frame_equal(raw, before)


def test_feature_frame_accepts_timestamp_column_or_index_equivalently():
    raw = _canonical_df()
    from_column = build_feature_frame(raw)
    from_index = build_feature_frame(raw.set_index("timestamp"))

    pd.testing.assert_index_equal(from_column.index, from_index.index)
    pd.testing.assert_series_equal(from_column["vwap_96"], from_index["vwap_96"])
    pd.testing.assert_series_equal(from_column["rvol_20"], from_index["rvol_20"])
    pd.testing.assert_series_equal(from_column["atr_pct_14"], from_index["atr_pct_14"])


def test_feature_frame_uses_canonical_delta_values():
    out = build_feature_frame(_canonical_df())

    assert out["delta"].iloc[-1] == pytest.approx(out["delta_volume"].iloc[-1])
    assert out["delta_ratio"].dropna().iloc[-1] == pytest.approx(0.2)
    assert out["taker_buy_ratio"].dropna().iloc[-1] == pytest.approx(0.6)
    assert out["cvd"].iloc[-1] == pytest.approx(out["delta_volume"].sum())


def test_feature_frame_has_no_fully_null_required_features_after_warmup():
    out = build_feature_frame(_canonical_df()).iloc[120:]
    required = [
        "vwap_96",
        "vwap_z_96",
        "cvd_window_96",
        "rvol_20",
        "atr_pct_14",
        "atr_pct_rank_200",
        "overextension_up_pct_50",
    ]

    assert all(out[col].notna().any() for col in required)


def test_feature_frame_emits_compatibility_aliases_for_hypothesis_lab():
    out = build_feature_frame(_canonical_df())

    assert out["vwap"].equals(out["vwap_96"])
    assert out["vwap_z"].equals(out["vwap_z_96"])
    assert out["cvd_window"].equals(out["cvd_window_96"])
    assert out["cvd_slope"].equals(out["cvd_slope_12"])
    assert out["atr"].equals(out["atr_14"])


def test_feature_frame_bucket_boundaries_are_stable():
    raw = _canonical_df()
    raw.loc[raw.index[-1], "delta_ratio"] = -0.5
    raw.loc[raw.index[-2], "delta_ratio"] = 0.5

    out = build_feature_frame(raw)

    assert out["delta_ratio_bucket"].iloc[-1] == "sell_aggressive"
    assert out["delta_ratio_bucket"].iloc[-2] == "buy_aggressive"


def test_feature_frame_derives_missing_context_and_bounds_ratios():
    raw = _canonical_df().drop(
        columns=[
            "taker_sell_volume",
            "taker_sell_quote_volume",
            "taker_buy_ratio",
            "delta_volume",
            "delta_ratio",
        ]
    )

    out = build_feature_frame(raw)

    assert out["taker_buy_ratio"].dropna().between(0, 1).all()
    assert out["delta_ratio"].dropna().between(-1, 1).all()
    assert out["delta_volume"].iloc[-1] == pytest.approx(out["taker_buy_volume"].iloc[-1] - out["taker_sell_volume"].iloc[-1])


def test_feature_frame_zero_volume_does_not_emit_infinite_features():
    raw = _canonical_df()
    raw.loc[raw.index[80:85], "volume"] = 0.0
    raw.loc[raw.index[80:85], "quote_volume"] = 0.0
    raw.loc[raw.index[80:85], "taker_buy_volume"] = 0.0
    raw.loc[raw.index[80:85], "taker_sell_volume"] = 0.0
    raw.loc[raw.index[80:85], "delta_volume"] = 0.0

    out = build_feature_frame(raw)
    numeric_features = out[REQUIRED_FEATURE_COLUMNS].select_dtypes(include=[np.number])

    assert not np.isinf(numeric_features.to_numpy()).any()


def test_close_location_pct_respects_candle_bounds():
    raw = _canonical_df()
    raw.loc[raw.index[-2], "close"] = raw.loc[raw.index[-2], "low"]
    raw.loc[raw.index[-1], "close"] = raw.loc[raw.index[-1], "high"]

    out = build_feature_frame(raw)

    assert out["close_location_pct"].iloc[-2] == pytest.approx(0.0)
    assert out["close_location_pct"].iloc[-1] == pytest.approx(1.0)


def test_participation_score_is_finite_and_bounded():
    raw = _canonical_df()
    raw.loc[raw.index[100], "volume"] = raw["volume"].iloc[100] * 20.0
    raw.loc[raw.index[100], "quote_volume"] = raw["quote_volume"].iloc[100] * 20.0
    raw.loc[raw.index[100], "num_trades"] = raw["num_trades"].iloc[100] * 20.0

    out = build_feature_frame(raw)

    assert not np.isinf(out["participation_score"].dropna().to_numpy()).any()
    assert out["participation_score"].dropna().between(0.0, 3.0).all()


def test_pressure_z_features_fill_after_warmup_when_flow_varies():
    raw = _canonical_df()
    raw["taker_buy_ratio"] = 0.55 + np.sin(np.arange(len(raw)) / 8.0) * 0.08
    raw["taker_buy_volume"] = raw["volume"] * raw["taker_buy_ratio"]
    raw["taker_sell_volume"] = raw["volume"] - raw["taker_buy_volume"]
    raw["delta_volume"] = raw["taker_buy_volume"] - raw["taker_sell_volume"]
    raw["delta_ratio"] = raw["delta_volume"] / raw["volume"]

    out = build_feature_frame(raw).iloc[120:]

    assert out["buy_pressure_z_96"].notna().any()
    assert out["sell_pressure_z_96"].notna().any()


def test_absorption_scores_respond_to_wicks_and_aggressive_flow():
    raw = _canonical_df()
    buy_row = 220
    sell_row = 221
    buy_target = raw.loc[buy_row, "timestamp"]
    sell_target = raw.loc[sell_row, "timestamp"]

    raw.loc[buy_row, ["open", "high", "low", "close"]] = [100.0, 112.0, 99.0, 100.5]
    raw.loc[buy_row, "volume"] = 1000.0
    raw.loc[buy_row, "taker_buy_volume"] = 950.0
    raw.loc[buy_row, "taker_sell_volume"] = 50.0

    raw.loc[sell_row, ["open", "high", "low", "close"]] = [100.0, 101.0, 88.0, 100.5]
    raw.loc[sell_row, "volume"] = 1000.0
    raw.loc[sell_row, "taker_buy_volume"] = 50.0
    raw.loc[sell_row, "taker_sell_volume"] = 950.0

    raw["delta_volume"] = raw["taker_buy_volume"] - raw["taker_sell_volume"]
    raw["delta_ratio"] = raw["delta_volume"] / raw["volume"]

    out = build_feature_frame(raw)

    assert out.loc[buy_target, "buy_absorption_score"] > out["buy_absorption_score"].median()
    assert out.loc[sell_target, "sell_absorption_score"] > out["sell_absorption_score"].median()


def test_breakout_flags_and_quality_scores():
    raw = _canonical_df()
    up_row = 80
    down_row = 160
    up_target = raw.loc[up_row, "timestamp"]
    down_target = raw.loc[down_row, "timestamp"]
    raw.loc[up_row, "close"] = raw["high"].iloc[59:79].max() + 5.0
    raw.loc[up_row, "high"] = raw.loc[up_row, "close"] + 0.5
    raw.loc[down_row, "close"] = raw["low"].iloc[139:159].min() - 5.0
    raw.loc[down_row, "low"] = raw.loc[down_row, "close"] - 0.5

    out = build_feature_frame(raw)

    assert bool(out.loc[up_target, "breakout_up_20"])
    assert bool(out.loc[down_target, "breakout_down_20"])
    assert out.loc[up_target, "breakout_quality_bucket"] in {"weak_up", "confirmed_up"}
    assert out.loc[down_target, "breakout_quality_bucket"] in {"weak_down", "confirmed_down"}


def test_cvd_divergence_flags_price_extremes_without_flow_confirmation():
    raw = _canonical_df()
    bear_row = 120
    bull_row = 200
    bear_target = raw.loc[bear_row, "timestamp"]
    bull_target = raw.loc[bull_row, "timestamp"]
    raw.loc[bear_row, "high"] = raw["high"].iloc[69:119].max() + 5.0
    raw.loc[bear_row, "close"] = raw.loc[bear_row, "high"] - 0.2
    raw.loc[bear_row, "delta_volume"] = -100.0
    raw.loc[bear_row, "delta_ratio"] = -0.5
    raw.loc[bull_row, "low"] = raw["low"].iloc[149:199].min() - 5.0
    raw.loc[bull_row, "close"] = raw.loc[bull_row, "low"] + 0.2
    raw.loc[bull_row, "delta_volume"] = 100.0
    raw.loc[bull_row, "delta_ratio"] = 0.5

    out = build_feature_frame(raw)

    assert bool(out.loc[bear_target, "bearish_cvd_divergence"])
    assert bool(out.loc[bull_target, "bullish_cvd_divergence"])


def test_feature_frame_does_not_recompute_past_when_last_bar_changes():
    raw = _canonical_df()
    baseline = build_feature_frame(raw)
    changed = raw.copy()
    changed.loc[changed.index[-1], "close"] = changed.loc[changed.index[-1], "close"] * 1.2
    changed.loc[changed.index[-1], "high"] = changed.loc[changed.index[-1], "high"] * 1.2

    updated = build_feature_frame(changed)
    compare_cols = ["vwap_96", "vwap_z_96", "cvd_window_96", "rvol_20", "atr_pct_14"]

    pd.testing.assert_frame_equal(baseline[compare_cols].iloc[:-1], updated[compare_cols].iloc[:-1])


def test_feature_readiness_report_passes_for_canonical_frame():
    raw = _canonical_df()
    raw["taker_buy_ratio"] = 0.55 + np.sin(np.arange(len(raw)) / 10.0) * 0.05
    report = build_feature_readiness_report(raw, warmup_bars=120)

    assert report["status"] == "PASS"
    assert report["missing_features"] == []
    assert report["missing_buckets"] == []
    assert report["fully_null_after_warmup"] == []
    assert report["infinite_values"] == 0
    assert report["unexpected_bucket_values"] == {}


def test_feature_layer_smoke_on_real_sol_parquet():
    data_dir = ROOT / "data" / "historical"
    df = load_historical_ohlcv("SOL", data_dir, index=True)
    out = build_feature_frame(df)
    report = build_feature_readiness_report(df)

    assert len(out) == len(df)
    assert report["status"] == "PASS"
    assert out[REQUIRED_FEATURE_COLUMNS].iloc[240:].notna().any().all()
