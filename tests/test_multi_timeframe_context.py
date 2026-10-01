# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.multi_timeframe_context import (  # noqa: E402
    add_mtf_context,
    build_mtf_readiness_report,
    resample_ohlcv,
)


def _canonical(n: int = 320) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="1h")
    close = np.linspace(100.0, 130.0, n) + np.sin(np.arange(n) / 5.0)
    volume = np.linspace(100.0, 180.0, n)
    return pd.DataFrame(
        {
            "timestamp": idx,
            "open": close - 0.2,
            "high": close + 0.8,
            "low": close - 0.8,
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
            "num_trades": np.linspace(50, 110, n),
            "taker_buy_volume": volume * 0.55,
            "taker_buy_quote_volume": volume * close * 0.55,
        }
    )


def _features(df: pd.DataFrame) -> pd.DataFrame:
    return df.set_index("timestamp")[["open", "high", "low", "close", "volume"]].copy()


def test_resample_ohlcv_aggregates_complete_4h_candles():
    df = _canonical(8)
    out = resample_ohlcv(df, "4h")

    assert len(out) == 2
    assert out.iloc[0]["open"] == pytest.approx(df.iloc[0]["open"])
    assert out.iloc[0]["close"] == pytest.approx(df.iloc[3]["close"])
    assert out.iloc[0]["high"] == pytest.approx(df.iloc[:4]["high"].max())
    assert out.iloc[0]["low"] == pytest.approx(df.iloc[:4]["low"].min())
    assert out.iloc[0]["volume"] == pytest.approx(df.iloc[:4]["volume"].sum())


def test_add_mtf_context_accepts_timestamp_column_or_index_and_does_not_mutate_raw():
    raw = _canonical()
    raw_before = raw.copy(deep=True)
    feature_indexed = _features(raw)
    feature_from_column = raw[["timestamp", "open", "high", "low", "close", "volume"]].copy()

    out_indexed = add_mtf_context(feature_indexed, raw)
    out_column = add_mtf_context(feature_from_column.set_index("timestamp"), raw.set_index("timestamp"))

    pd.testing.assert_frame_equal(raw, raw_before)
    pd.testing.assert_series_equal(out_indexed["mtf_trend_alignment"], out_column["mtf_trend_alignment"])
    assert "mtf_4h_trend_bucket" in out_indexed.columns
    assert "mtf_1d_trend_bucket" in out_indexed.columns


def test_causal_alignment_uses_only_closed_higher_timeframe_candles():
    raw = _canonical(8)
    features = _features(raw)
    out = add_mtf_context(features, raw, timeframes=("4h",))

    assert pd.isna(out.loc[pd.Timestamp("2026-01-01 02:00:00"), "mtf_4h_volatility_bucket"])
    assert out.loc[pd.Timestamp("2026-01-01 03:00:00"), "mtf_4h_volatility_bucket"] == "normal"
    assert out.loc[pd.Timestamp("2026-01-01 04:00:00"), "mtf_4h_volatility_bucket"] == "normal"


def test_lookahead_smoke_last_4h_change_does_not_change_past_context():
    raw = _canonical(96)
    base = add_mtf_context(_features(raw), raw)
    changed = raw.copy()
    changed.loc[changed.index[-16:], ["open", "high", "low", "close"]] *= 1.25
    after = add_mtf_context(_features(changed), changed)

    cols = [col for col in base.columns if col.startswith("mtf_")]
    pd.testing.assert_frame_equal(base[cols].iloc[:-16], after[cols].iloc[:-16])


def test_mtf_readiness_and_bucket_values_are_deterministic():
    raw = _canonical(1500)
    out = add_mtf_context(_features(raw), raw)
    report = build_mtf_readiness_report(out)

    assert report["status"] == "PASS"
    assert set(out["mtf_4h_volatility_bucket"].dropna().unique()) <= {"low", "normal", "high", "extreme"}
    assert set(out["mtf_trend_alignment"].dropna().unique()) <= {"bullish", "bearish", "mixed", "neutral"}


def test_mtf_no_trade_is_true_for_extreme_volatility():
    raw = _canonical(1500)
    raw.loc[raw.index[-80:], "high"] = raw.loc[raw.index[-80:], "close"] * 1.25
    raw.loc[raw.index[-80:], "low"] = raw.loc[raw.index[-80:], "close"] * 0.75
    out = add_mtf_context(_features(raw), raw)

    assert out["mtf_no_trade"].tail(20).any()

