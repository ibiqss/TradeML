# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.task_indicator_lab import (  # noqa: E402
    EXIT_PROFILES,
    TASK_SPECS,
    build_report,
    build_task_indicator_frame,
    classify_market_type,
    classify_volatility_bucket,
    evaluate_spec,
    generate_task_signals,
)


def _spec(name: str):
    return next(spec for spec in TASK_SPECS if spec.name == name)


def _base_features(n: int = 280) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    f = pd.DataFrame(index=idx)
    f["open"] = 100.0
    f["high"] = 101.0
    f["low"] = 99.0
    f["close"] = 100.0
    f["volume"] = 100.0
    f["vwap_96"] = 100.0
    f["ema_50"] = 100.0
    f["ema_200"] = 99.0
    f["trend_regime_bucket"] = "uptrend"
    f["market_type"] = "trend_up"
    f["volatility_bucket"] = "normal"
    f["price_vs_vwap_96_pct"] = 0.0
    f["close_location_pct"] = 0.6
    f["participation_score"] = 1.5
    f["delta_ratio"] = 0.20
    f["bearish_cvd_divergence"] = False
    f["bullish_cvd_divergence"] = False
    f["buy_absorption_score"] = 0.0
    f["sell_absorption_score"] = 0.8
    f["breakout_up_20"] = False
    f["breakout_down_20"] = False
    f["breakout_participation_score"] = 0.5
    f["atr_pct_rank_200"] = 0.5
    f["range_expansion_ratio"] = 1.0
    f["rvol_20"] = 1.0
    f["choppiness_14"] = 45.0
    f["adx_14"] = 22.0
    f["btc_trend"] = "range"
    f["eth_trend"] = "range"
    f["btc_vol_rank"] = 0.5
    f["corr_btc_96"] = 0.0
    f["sol_vs_btc_rs_96"] = 0.0
    return f


def test_market_type_and_volatility_boundaries_are_deterministic():
    assert classify_volatility_bucket(0.24) == "low"
    assert classify_volatility_bucket(0.25) == "normal"
    assert classify_volatility_bucket(0.70) == "high"
    assert classify_volatility_bucket(0.90) == "extreme"

    row = pd.Series(
        {
            "atr_pct_rank_200": 0.95,
            "range_expansion_ratio": 2.0,
            "rvol_20": 1.5,
            "choppiness_14": 35.0,
            "adx_14": 30.0,
            "trend_regime_bucket": "uptrend",
        }
    )
    assert classify_market_type(row) == "chaos_no_trade"
    row["atr_pct_rank_200"] = 0.20
    row["range_expansion_ratio"] = 0.8
    row["rvol_20"] = 0.7
    assert classify_market_type(row) == "squeeze"
    row["atr_pct_rank_200"] = 0.50
    row["range_expansion_ratio"] = 1.0
    row["rvol_20"] = 1.0
    assert classify_market_type(row) == "trend_up"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("vwap_reclaim_reject", "LONG"),
        ("trend_pullback_reaction", "LONG"),
        ("breakout_structure_retest", "LONG"),
        ("fvg_retest_reaction", "LONG"),
        ("liquidity_sweep_reversal", "LONG"),
        ("hull_cross_timing", "LONG"),
    ],
)
def test_each_trigger_generates_expected_signal(name, expected):
    f = _base_features()
    target = f.index[-1]
    prev = f.index[-2]

    if name == "vwap_reclaim_reject":
        f.loc[prev, ["close", "vwap_96"]] = [99.5, 100.0]
        f.loc[target, ["open", "close", "vwap_96"]] = [100.1, 100.8, 100.0]
    elif name == "trend_pullback_reaction":
        f.loc[target, ["low", "open", "close", "ema_50", "close_location_pct"]] = [99.8, 100.0, 100.8, 100.0, 0.8]
    elif name == "breakout_structure_retest":
        f.loc[target, ["breakout_up_20", "close_location_pct"]] = [True, 0.8]
    elif name == "fvg_retest_reaction":
        f.loc[f.index[-4], ["high", "low", "open", "close"]] = [101.0, 99.0, 100.0, 100.5]
        f.loc[f.index[-2], ["high", "low", "open", "close"]] = [105.0, 104.0, 104.2, 104.8]
        f.loc[target, ["high", "low", "open", "close"]] = [104.7, 102.4, 102.6, 104.0]
    elif name == "liquidity_sweep_reversal":
        f.loc[f.index[-25:-1], ["low", "high"]] = [99.0, 101.0]
        f.loc[target, ["low", "open", "close"]] = [98.5, 98.8, 99.8]
    elif name == "hull_cross_timing":
        f["close"] = list(np.linspace(110, 95, len(f) - 35)) + list(np.linspace(95, 115, 35))
        f["open"] = f["close"].shift(1).fillna(f["close"])
        f["high"] = f[["open", "close"]].max(axis=1) + 0.5
        f["low"] = f[["open", "close"]].min(axis=1) - 0.5

    signals = generate_task_signals(f, _spec(name), stage="S0")
    if name == "hull_cross_timing":
        assert expected in set(signals.dropna().tail(40))
    else:
        assert signals.loc[target] == expected


def test_flow_guardian_blocks_adverse_flow():
    f = _base_features()
    target = f.index[-1]
    f.loc[f.index[-2], ["close", "vwap_96"]] = [99.5, 100.0]
    f.loc[target, ["open", "close", "vwap_96", "delta_ratio", "participation_score"]] = [100.1, 100.8, 100.0, -0.25, 1.5]

    assert generate_task_signals(f, _spec("vwap_reclaim_reject"), stage="S3").loc[target] == "LONG"
    assert pd.isna(generate_task_signals(f, _spec("vwap_reclaim_reject"), stage="S4").loc[target])


def test_btc_eth_sentinel_blocks_disagreeing_context():
    f = _base_features()
    target = f.index[-1]
    f.loc[f.index[-2], ["close", "vwap_96"]] = [99.5, 100.0]
    f.loc[target, ["open", "close", "vwap_96", "delta_ratio", "participation_score", "close_location_pct"]] = [100.1, 100.8, 100.0, 0.2, 1.5, 0.8]
    f.loc[target, ["btc_trend", "eth_trend", "corr_btc_96", "btc_vol_rank"]] = ["down", "down", 0.8, 0.5]

    assert generate_task_signals(f, _spec("vwap_reclaim_reject"), stage="S4").loc[target] == "LONG"
    assert pd.isna(generate_task_signals(f, _spec("vwap_reclaim_reject"), stage="S5").loc[target])


def test_ablation_signal_count_never_increases():
    f = _base_features()
    f["close"] = list(np.linspace(100, 110, len(f)))
    f["open"] = f["close"] - 0.2
    f["high"] = f["close"] + 0.6
    f["low"] = f["close"] - 0.6
    f["breakout_up_20"] = True
    counts = [
        int(generate_task_signals(f, _spec("breakout_structure_retest"), stage=stage).notna().sum())
        for stage in ["S0", "S1", "S2", "S3", "S4", "S5"]
    ]
    assert counts == sorted(counts, reverse=True)


def test_exit_profiles_do_not_change_signals(tmp_path):
    idx = pd.date_range("2026-01-01", periods=320, freq="15min")
    close = np.linspace(100.0, 120.0, len(idx))
    volume = np.linspace(100.0, 200.0, len(idx))
    df = pd.DataFrame(
        {
            "timestamp": idx,
            "open": close - 0.2,
            "high": close + 0.7,
            "low": close - 0.7,
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
            "num_trades": np.linspace(50, 100, len(idx)),
            "taker_buy_volume": volume * 0.60,
            "taker_buy_quote_volume": volume * close * 0.60,
        }
    )
    indexed_df = df.set_index("timestamp")
    features = build_task_indicator_frame(df)
    spec = _spec("trend_pullback_reaction")
    result = evaluate_spec(indexed_df, features, spec, windows=2)
    expected_signals = generate_task_signals(features, spec, stage="S5")
    expected_counts = {
        "long": int((expected_signals == "LONG").sum()),
        "short": int((expected_signals == "SHORT").sum()),
        "total": int(expected_signals.notna().sum()),
    }
    assert {row["profile"] for row in result["exit_profiles"]} == set(EXIT_PROFILES)
    assert result["final_signals"] == expected_counts
    assert {tuple(row["signals"].items()) for row in result["exit_profiles"]} == {tuple(expected_counts.items())}


def test_lookahead_smoke_last_bar_change_does_not_change_past_signals():
    f = _base_features()
    f.loc[f.index[-2], ["close", "vwap_96"]] = [99.5, 100.0]
    f.loc[f.index[-1], ["open", "close", "vwap_96"]] = [100.1, 100.8, 100.0]
    baseline = generate_task_signals(f, _spec("vwap_reclaim_reject"), stage="S5").iloc[:-1]
    changed = f.copy()
    changed.loc[changed.index[-1], ["open", "high", "low", "close"]] = [200.0, 220.0, 180.0, 210.0]
    after = generate_task_signals(changed, _spec("vwap_reclaim_reject"), stage="S5").iloc[:-1]
    pd.testing.assert_series_equal(baseline, after)


def test_build_report_shape(tmp_path):
    csv_path = tmp_path / "SOLUSDT_15m.csv"
    idx = pd.date_range("2026-01-01", periods=320, freq="15min")
    close = np.linspace(100.0, 120.0, len(idx))
    volume = np.linspace(100.0, 180.0, len(idx))
    df = pd.DataFrame(
        {
            "timestamp": idx,
            "open": close - 0.2,
            "high": close + 0.7,
            "low": close - 0.7,
            "close": close,
            "volume": volume,
            "quote_volume": volume * close,
            "num_trades": np.linspace(50, 100, len(idx)),
            "taker_buy_volume": volume * 0.58,
            "taker_buy_quote_volume": volume * close * 0.58,
        }
    )
    df.to_csv(csv_path, index=False)
    report = build_report("SOL", tmp_path, windows=2)
    assert report["schema_version"] == "task_indicator_lab_v1"
    assert report["method"] == "ablation"
    assert {item["name"] for item in report["hypotheses"]} == {spec.name for spec in TASK_SPECS}
