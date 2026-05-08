# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.hypothesis_lab import (  # noqa: E402
    HYPOTHESES,
    build_failure_diagnostics,
    build_report,
    enrich_trades_with_context,
    generate_signals,
    signal_liquidity_sweep_reversal,
    signal_mean_reversion,
    signal_mean_reversion_trend_filtered,
    signal_mean_reversion_trend_filtered_low_atr,
    signal_mean_reversion_trend_filtered_low_atr_quiet_tape,
)


def _df(n=260):
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    close = np.linspace(100.0, 110.0, n)
    return pd.DataFrame(
        {
            "open": close - 0.1,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(n, 100.0),
            "taker_buy_volume": np.full(n, 50.0),
        },
        index=idx,
    )


def test_mean_reversion_generates_extreme_signals():
    df = _df(100)
    df.iloc[60, df.columns.get_loc("close")] = 80.0
    df.iloc[61, df.columns.get_loc("close")] = 120.0

    signals = signal_mean_reversion(df, {"window": 20, "entry_z": 2.0})

    assert (signals == "LONG").sum() >= 1
    assert (signals == "SHORT").sum() >= 1


def test_liquidity_sweep_reversal_generates_sweep_signal():
    df = _df(80)
    target = df.index[40]
    df.loc[target, "low"] = 90.0
    df.loc[target, "open"] = 103.0
    df.loc[target, "close"] = 104.0

    signals = signal_liquidity_sweep_reversal(df, {"lookback": 20})

    assert signals.loc[target] == "LONG"


def test_all_hypotheses_return_signal_series():
    df = _df(260)

    for spec in HYPOTHESES:
        signals = generate_signals(df, spec)
        assert isinstance(signals, pd.Series)
        assert signals.index.equals(df.index)


def test_trend_filtered_mean_reversion_respects_ema_direction():
    df = _df(260)
    target = df.index[220]
    df.loc[target, "close"] = df["close"].iloc[219] - 2.0
    df.loc[target, "open"] = df.loc[target, "close"] + 0.2
    df.loc[target, "low"] = df.loc[target, "close"] - 0.5
    df.loc[target, "high"] = df.loc[target, "open"] + 0.5

    signals = signal_mean_reversion_trend_filtered(
        df,
        {"window": 40, "entry_z": 2.0, "ema_period": 200, "volume_window": 20, "min_volume_ratio": 0.1},
    )

    assert signals.loc[target] == "LONG"


def test_low_atr_variant_blocks_high_atr_signal():
    df = _df(260)
    target = df.index[220]
    df.loc[target, "close"] = df["close"].iloc[219] - 2.0
    df.loc[target, "open"] = df.loc[target, "close"] + 0.2
    df.loc[target, "low"] = df.loc[target, "close"] - 20.0
    df.loc[target, "high"] = df.loc[target, "open"] + 20.0

    params = {"window": 40, "entry_z": 2.0, "ema_period": 200, "volume_window": 20, "min_volume_ratio": 0.1, "max_atr_pct": 0.6}
    base = signal_mean_reversion_trend_filtered(df, params)
    filtered = signal_mean_reversion_trend_filtered_low_atr(df, params)

    assert base.loc[target] == "LONG"
    assert pd.isna(filtered.loc[target])


def test_quiet_tape_variant_blocks_relative_volume_surge():
    df = _df(260)
    target = df.index[220]
    df.loc[target, "close"] = df["close"].iloc[219] - 2.0
    df.loc[target, "open"] = df.loc[target, "close"] + 0.2
    df.loc[target, "low"] = df.loc[target, "close"] - 0.5
    df.loc[target, "high"] = df.loc[target, "open"] + 0.5
    df.loc[target, "volume"] = 500.0

    params = {
        "window": 40,
        "entry_z": 2.0,
        "ema_period": 200,
        "volume_window": 20,
        "min_volume_ratio": 0.1,
        "max_atr_pct": 2.0,
        "max_rvol_20": 1.8,
    }
    base = signal_mean_reversion_trend_filtered_low_atr(df, params)
    filtered = signal_mean_reversion_trend_filtered_low_atr_quiet_tape(df, params)

    assert base.loc[target] == "LONG"
    assert pd.isna(filtered.loc[target])


def test_build_report_contains_all_hypotheses(tmp_path):
    csv_path = tmp_path / "SOLUSDT_15m.csv"
    df = _df(300).reset_index(names="timestamp")
    df.to_csv(csv_path, index=False)

    report = build_report("SOL", tmp_path, windows=2)

    assert report["report"] == "HYPOTHESIS_LAB_BASELINE_V1"
    assert {h["name"] for h in report["hypotheses"]} == {s.name for s in HYPOTHESES}
    assert len(report["ranking"]) == len(HYPOTHESES)


def test_trade_diagnostics_include_mae_mfe_context_and_time_groups():
    df = _df(80)
    trades = pd.DataFrame(
        [
            {
                "entry_time": df.index[40],
                "exit_time": df.index[45],
                "side": "LONG",
                "entry_price": 101.5,
                "exit_price": 103.0,
                "size": 1.0,
                "pnl": 1.5,
                "reason": "TP",
            },
            {
                "entry_time": df.index[50],
                "exit_time": df.index[55],
                "side": "SHORT",
                "entry_price": 102.5,
                "exit_price": 104.0,
                "size": 1.0,
                "pnl": -1.5,
                "reason": "SL",
            },
        ]
    )

    enriched = enrich_trades_with_context(trades, df)
    diagnostics = build_failure_diagnostics(trades, df)

    assert {
        "mae_pct",
        "mfe_pct",
        "mae_atr",
        "mfe_atr",
        "trend_context",
        "entry_hour",
        "vwap_z_bucket",
        "delta_ratio_bucket",
        "rvol_bucket",
        "atr_regime_bucket",
        "overextension_bucket",
        "taker_buy_ratio_bucket",
    }.issubset(enriched.columns)
    assert "mae_mfe" in diagnostics
    assert "by_reason" in diagnostics
    assert "by_hour" in diagnostics
    assert "by_vwap_z_bucket" in diagnostics
    assert "by_delta_bucket" in diagnostics
    assert "by_rvol_bucket" in diagnostics
    assert "by_atr_regime_bucket" in diagnostics
    assert "by_overextension_bucket" in diagnostics
    assert "by_taker_buy_ratio_bucket" in diagnostics
    assert "worst_failure_clusters" in diagnostics
    assert "filter_candidates" in diagnostics
