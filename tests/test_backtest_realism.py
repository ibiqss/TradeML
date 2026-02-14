# -*- coding: utf-8 -*-
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from optimized_backtest import OptimizedBacktest


def _make_precomputed_df(n=61):
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    open_arr = np.full(n, 100.0)
    close_arr = np.full(n, 101.0)
    high_arr = np.full(n, 101.5)
    low_arr = np.full(n, 99.5)

    # Critical setup: signal candle (idx=59) is RED, execution candle (i=60) is GREEN.
    # If look-ahead exists, long entry would incorrectly pass.
    open_arr[59] = 101.0
    close_arr[59] = 100.0
    open_arr[60] = 100.0
    close_arr[60] = 101.0

    return pd.DataFrame(
        {
            "open": open_arr,
            "high": high_arr,
            "low": low_arr,
            "close": close_arr,
            "volume": np.full(n, 200.0),
            "t3": np.full(n, 99.0),
            "adx": np.full(n, 30.0),
            "pdi": np.full(n, 30.0),
            "mdi": np.full(n, 10.0),
            "wae": np.full(n, 5.0),
            "wae_exp": np.full(n, 1.0),
            "atr": np.full(n, 1.0),
            "rsi": np.full(n, 50.0),
            "vol_avg": np.full(n, 100.0),
            "atr_avg_50": np.full(n, 1.0),
            "h1_close": np.full(n, 2.0),
            "h1_t3": np.full(n, 1.0),
            "h4_close": np.full(n, 2.0),
            "h4_t3": np.full(n, 1.0),
        },
        index=idx,
    )


def _make_long_entry_df_same_bar_stop(n=61):
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    open_arr = np.full(n, 100.0)
    close_arr = np.full(n, 100.5)
    high_arr = np.full(n, 101.0)
    low_arr = np.full(n, 99.8)

    # Signal candle (idx=59) must be green for long entry.
    open_arr[59] = 100.0
    close_arr[59] = 101.0

    # Entry bar (i=60): stop-loss should be hit intrabar.
    open_arr[60] = 100.0
    close_arr[60] = 100.0
    high_arr[60] = 100.6
    low_arr[60] = 98.5

    return pd.DataFrame(
        {
            "open": open_arr,
            "high": high_arr,
            "low": low_arr,
            "close": close_arr,
            "volume": np.full(n, 200.0),
            "t3": np.full(n, 99.0),
            "adx": np.full(n, 30.0),
            "pdi": np.full(n, 30.0),
            "mdi": np.full(n, 10.0),
            "wae": np.full(n, 5.0),
            "wae_exp": np.full(n, 1.0),
            "atr": np.full(n, 1.0),
            "rsi": np.full(n, 50.0),
            "vol_avg": np.full(n, 100.0),
            "atr_avg_50": np.full(n, 1.0),
            "h1_close": np.full(n, 2.0),
            "h1_t3": np.full(n, 1.0),
            "h4_close": np.full(n, 2.0),
            "h4_t3": np.full(n, 1.0),
        },
        index=idx,
    )


def test_entry_color_uses_signal_candle_no_lookahead():
    df = _make_precomputed_df()
    bt = OptimizedBacktest(
        volume_mult_long=1.0,
        slippage_model="fixed",
        dual_hit_policy="conservative",
    )
    result = bt.run(df)

    assert "error" in result
    assert len(bt.trades) == 0


def test_partial_trigger_uses_leveraged_pnl():
    bt = OptimizedBacktest(
        leverage=10,
        partial_close_pct=1.0,
        partial_size=0.5,
        slippage_model="fixed",
    )
    bt.position = {
        "side": "LONG",
        "entry_price": 100.0,
        "entry_time": pd.Timestamp("2026-01-01 00:00:00"),
        "sl": 90.0,
        "tp": 120.0,
        "size": 1.0,
        "atr": 1.0,
        "funding_paid": 0.0,
        "next_funding_ts": pd.Timestamp("2026-01-01 08:00:00"),
    }

    bt._check_exit(
        {"open": 100.0, "high": 100.3, "low": 99.9, "close": 100.2},
        pd.Timestamp("2026-01-01 00:15:00"),
    )

    assert any(t["reason"] == "PARTIAL" for t in bt.trades)


def test_dual_hit_conservative_prefers_stop_loss():
    bt = OptimizedBacktest(dual_hit_policy="conservative", slippage_model="fixed")
    bt.position = {
        "side": "LONG",
        "entry_price": 100.0,
        "entry_time": pd.Timestamp("2026-01-01 00:00:00"),
        "sl": 99.0,
        "tp": 101.0,
        "size": 1.0,
        "atr": 1.0,
        "funding_paid": 0.0,
        "next_funding_ts": pd.Timestamp("2026-01-01 08:00:00"),
    }

    bt._check_exit(
        {"open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0},
        pd.Timestamp("2026-01-01 00:15:00"),
    )

    assert bt.position is None
    assert len(bt.trades) == 1
    assert bt.trades[0]["reason"] == "SL"


def test_funding_cost_applied_on_schedule():
    bt = OptimizedBacktest(funding_rate_per_8h=0.001)
    bt.position = {
        "side": "LONG",
        "entry_price": 100.0,
        "entry_time": pd.Timestamp("2026-01-01 00:00:00"),
        "sl": 95.0,
        "tp": 105.0,
        "size": 1.0,
        "atr": 1.0,
        "funding_paid": 0.0,
        "next_funding_ts": pd.Timestamp("2026-01-01 08:00:00"),
    }
    capital_before = bt.capital

    bt._apply_funding_cost(pd.Timestamp("2026-01-01 08:00:00"))

    assert bt.capital < capital_before
    assert round(capital_before - bt.capital, 2) == 1.0


def test_tp_exit_uses_maker_fee_rate():
    bt = OptimizedBacktest(
        leverage=1,
        slippage_model="fixed",
        maker_fee_rate=0.0,
        taker_fee_rate=0.02,
    )
    bt.position = {
        "side": "LONG",
        "entry_price": 100.0,
        "entry_time": pd.Timestamp("2026-01-01 00:00:00"),
        "sl": 95.0,
        "tp": 101.0,
        "size": 1.0,
        "atr": 1.0,
        "funding_paid": 0.0,
        "next_funding_ts": pd.Timestamp("2026-01-01 08:00:00"),
    }

    bt._check_exit(
        {"open": 100.0, "high": 101.2, "low": 99.8, "close": 100.6},
        pd.Timestamp("2026-01-01 00:15:00"),
    )

    assert bt.trades[-1]["reason"] == "TP"
    assert bt.trades[-1]["pnl"] == 1.0


def test_tp_fill_mode_through_requires_buffer_cross():
    bt = OptimizedBacktest(
        leverage=1,
        slippage_model="fixed",
        tp_fill_mode="through",
        tp_fill_buffer_bps=10.0,
    )
    bt.position = {
        "side": "LONG",
        "entry_price": 100.0,
        "entry_time": pd.Timestamp("2026-01-01 00:00:00"),
        "sl": 95.0,
        "tp": 101.0,
        "size": 1.0,
        "atr": 1.0,
        "funding_paid": 0.0,
        "next_funding_ts": pd.Timestamp("2026-01-01 08:00:00"),
    }

    bt._check_exit(
        {"open": 100.0, "high": 101.05, "low": 99.9, "close": 100.7},
        pd.Timestamp("2026-01-01 00:15:00"),
    )
    assert bt.position is not None

    bt._check_exit(
        {"open": 100.7, "high": 101.2, "low": 100.1, "close": 101.0},
        pd.Timestamp("2026-01-01 00:30:00"),
    )
    assert bt.position is None
    assert bt.trades[-1]["reason"] == "TP"


def test_entry_with_zero_latency_can_exit_same_bar():
    df = _make_long_entry_df_same_bar_stop()
    bt = OptimizedBacktest(
        slippage_model="fixed",
        slippage=0.0,
        leverage=1,
        entry_latency_bars=0,
        adx_threshold_long=20,
        volume_mult_long=1.0,
        sl_atr_mult=1.0,
        tp_atr_mult=2.0,
    )

    bt.run(df)

    assert len(bt.trades) >= 1
    assert bt.trades[-1]["reason"] in {"SL", "TS", "BE"}


def test_max_bars_supports_extended_window():
    bt = OptimizedBacktest(max_bars=48)
    assert bt.max_bars == 48
