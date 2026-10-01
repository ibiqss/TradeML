# -*- coding: utf-8 -*-
"""Backtest engine realism tests - signal-agnostic."""

import pytest
import sys

pytestmark = pytest.mark.unit
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))

from optimized_backtest import OptimizedBacktest


def _make_base_df(n=61):
    """Minimal OHLCV + ATR dataframe for tests."""
    idx = pd.date_range("2026-01-01", periods=n, freq="1h")
    return pd.DataFrame(
        {
            "open": np.full(n, 100.0),
            "high": np.full(n, 101.5),
            "low": np.full(n, 99.5),
            "close": np.full(n, 101.0),
            "volume": np.full(n, 200.0),
            "atr": np.full(n, 1.0),
        },
        index=idx,
    )


def _make_same_bar_stop_df(n=61):
    """OHLCV where entry bar hits stop-loss intrabar."""
    idx = pd.date_range("2026-01-01", periods=n, freq="1h")
    open_arr = np.full(n, 100.0)
    close_arr = np.full(n, 100.5)
    high_arr = np.full(n, 101.0)
    low_arr = np.full(n, 99.8)

    # Entry bar (i=60): SL should be hit intrabar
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
            "atr": np.full(n, 1.0),
        },
        index=idx,
    )


def test_no_trades_without_signals():
    """Backtest without signals produces no trades."""
    df = _make_base_df()
    bt = OptimizedBacktest(slippage_model="fixed")
    result = bt.run(df)
    assert len(bt.trades) == 0


def test_run_resets_state_between_invocations():
    """A reused engine instance must not leak trades/capital into the next run."""
    df = _make_base_df(n=70)
    bt = OptimizedBacktest(
        slippage_model="fixed",
        slippage=0.0,
        leverage=1,
        fee_rate=0.0,
        taker_fee_rate=0.0,
        sl_atr_mult=5.0,
        tp_atr_mult=10.0,
        max_bars=3,
        stale_timeout_bars=0,
        partial_close_pct=999.0,
        retrace_trigger=999.0,
    )
    bt._external_signals = {df.index[59]: "LONG"}
    first = bt.run(df)
    assert "error" not in first
    assert len(bt.trades) >= 1

    bt._external_signals = None
    second = bt.run(df)

    assert second["error"] == "No trades"
    assert len(bt.trades) == 0
    assert bt.capital == bt.initial_capital


def test_final_eod_loss_is_included_in_drawdown():
    """A loss closed at final EOD must still count toward max drawdown."""
    df = _make_base_df(n=62)
    df.loc[df.index[61], ["open", "high", "low", "close"]] = [100.0, 100.2, 80.0, 80.0]
    bt = OptimizedBacktest(
        slippage_model="fixed",
        slippage=0.0,
        leverage=1,
        fee_rate=0.0,
        taker_fee_rate=0.0,
        sl_atr_mult=50.0,
        tp_atr_mult=50.0,
        max_bars=96,
        stale_timeout_bars=0,
        partial_close_pct=999.0,
        retrace_trigger=999.0,
    )
    bt._external_signals = {df.index[59]: "LONG"}

    result = bt.run(df)

    assert "error" not in result
    assert bt.trades[-1]["reason"] == "EOD"
    assert result["total_pnl_pct"] < 0
    assert result["max_drawdown"] > 0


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


def test_stop_market_gap_fills_at_open_not_trigger_price():
    bt = OptimizedBacktest(
        leverage=1,
        slippage_model="fixed",
        slippage=0.0,
        min_slippage=0.0,
    )
    bt.position = {
        "side": "LONG",
        "entry_price": 100.0,
        "entry_time": pd.Timestamp("2026-01-01 00:00:00"),
        "sl": 99.0,
        "tp": 110.0,
        "size": 1.0,
        "atr": 1.0,
        "funding_paid": 0.0,
        "next_funding_ts": pd.Timestamp("2026-01-01 08:00:00"),
    }

    bt._check_exit(
        {"open": 90.0, "high": 91.0, "low": 89.0, "close": 90.5},
        pd.Timestamp("2026-01-01 00:15:00"),
    )

    assert bt.position is None
    assert bt.trades[0]["reason"] == "SL"
    assert bt.trades[0]["exit_price"] == 90.0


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
    # notional = size * price (size already leveraged) = 1.0 * 100.0 = 100
    # funding = 100 * 0.001 = 0.1
    assert round(capital_before - bt.capital, 2) == 0.1


def test_tp_exit_defaults_to_market_taker_fee_and_slippage():
    bt = OptimizedBacktest(
        leverage=1,
        slippage_model="fixed",
        slippage=0.01,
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
    # TP is aligned with live TAKE_PROFIT_MARKET: adverse slippage + taker fee.
    # Fixed slippage is capped by the engine max_slippage default (0.3%).
    assert round(bt.trades[-1]["exit_price"], 3) == 100.697
    assert round(bt.trades[-1]["pnl"], 4) == -1.3169


def test_tp_limit_mode_uses_maker_fee_rate():
    bt = OptimizedBacktest(
        leverage=1,
        slippage_model="fixed",
        maker_fee_rate=0.0,
        taker_fee_rate=0.02,
        tp_execution_mode="limit",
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


def test_entry_with_zero_latency_checks_stop_on_entry_bar():
    """The next-open entry candle is included in protective exits."""
    df = _make_same_bar_stop_df(n=62)
    bt = OptimizedBacktest(
        slippage_model="fixed",
        slippage=0.0,
        leverage=1,
        entry_latency_bars=0,
        sl_atr_mult=1.0,
        tp_atr_mult=2.0,
    )
    # Provide signal via _external_signals at the signal candle (idx=59)
    signal_ts = df.index[59]
    bt._external_signals = {signal_ts: "LONG"}

    bt.run(df)

    assert len(bt.trades) == 1
    assert bt.trades[-1]["reason"] == "SL"
    assert bt.trades[-1]["exit_time"] == bt.trades[-1]["entry_time"]


def test_max_bars_supports_extended_window():
    bt = OptimizedBacktest(max_bars=48)
    assert bt.max_bars == 48


def test_pending_entry_with_latency_opens_on_scheduled_bar():
    """Signal with latency should open on exact scheduled future bar."""
    df = _make_base_df(n=70)
    bt = OptimizedBacktest(
        slippage_model="fixed",
        slippage=0.0,
        leverage=1,
        entry_latency_bars=1,
        sl_atr_mult=5.0,
        tp_atr_mult=10.0,
        max_bars=96,
        early_bars=0,
        stale_timeout_bars=0,
    )

    # Signal generated from candle idx=59 at processing bar i=60.
    signal_ts = df.index[59]
    bt._external_signals = {signal_ts: "LONG"}

    bt.run(df)

    assert len(bt.trades) >= 1
    assert pd.Timestamp(bt.trades[0]["entry_time"]) == df.index[61]


def test_hard_exit_priority_over_early_close_exit():
    """If intrabar SL hits, EARLY close-exit must not override it."""
    bt = OptimizedBacktest(
        leverage=10,
        slippage_model="fixed",
        early_bars=5,
        early_pnl_threshold=-1.0,
    )
    bt.position = {
        "side": "LONG",
        "entry_price": 100.0,
        "entry_time": pd.Timestamp("2026-01-01 00:00:00"),
        "sl": 99.0,
        "tp": 110.0,
        "size": 1.0,
        "atr": 1.0,
        "funding_paid": 0.0,
        "next_funding_ts": pd.Timestamp("2026-01-01 08:00:00"),
    }

    bt._check_exit(
        {"open": 100.0, "high": 100.2, "low": 98.7, "close": 99.2},
        pd.Timestamp("2026-01-01 00:15:00"),
    )

    assert bt.position is None
    assert bt.trades[-1]["reason"] == "SL"


def test_hard_exit_priority_over_max_time_close_exit():
    """If max-time and SL happen on same bar, hard SL should win."""
    bt = OptimizedBacktest(
        leverage=1,
        slippage_model="fixed",
        max_bars=1,
    )
    bt.position = {
        "side": "LONG",
        "entry_price": 100.0,
        "entry_time": pd.Timestamp("2026-01-01 00:00:00"),
        "sl": 99.5,
        "tp": 110.0,
        "size": 1.0,
        "atr": 1.0,
        "funding_paid": 0.0,
        "next_funding_ts": pd.Timestamp("2026-01-01 08:00:00"),
    }

    bt._check_exit(
        {"open": 100.0, "high": 100.3, "low": 99.0, "close": 99.9},
        pd.Timestamp("2026-01-01 00:15:00"),
    )

    assert bt.position is None
    assert bt.trades[-1]["reason"] == "SL"


def test_stale_requires_no_progress_and_no_current_profit_floor():
    """STALE should not trigger if close reaches stale profit floor."""
    bt = OptimizedBacktest(
        leverage=1,
        slippage_model="fixed",
        stale_timeout_bars=2,
        stale_min_profit=0.005,  # 0.5%
    )
    bt.position = {
        "side": "LONG",
        "entry_price": 100.0,
        "entry_time": pd.Timestamp("2026-01-01 00:00:00"),
        "sl": 90.0,
        "tp": 130.0,
        "size": 1.0,
        "atr": 1.0,
        "funding_paid": 0.0,
        "next_funding_ts": pd.Timestamp("2026-01-01 08:00:00"),
        "bars_in_trade": 1,
        "highest_pnl": 0.3,
    }

    bt._check_exit(
        {"open": 100.0, "high": 100.7, "low": 99.8, "close": 100.6},
        pd.Timestamp("2026-01-01 00:30:00"),
    )

    assert bt.position is not None
    assert not any(t["reason"] == "STALE" for t in bt.trades)


def test_early_exit_blocked_when_mfe_guard_reached():
    """EARLY should not trigger after meaningful positive MFE is seen."""
    bt = OptimizedBacktest(
        leverage=10,
        slippage_model="fixed",
        early_bars=2,
        early_pnl_threshold=-1.0,
        early_mfe_guard=0.25,
    )
    bt.position = {
        "side": "LONG",
        "entry_price": 100.0,
        "entry_time": pd.Timestamp("2026-01-01 00:00:00"),
        "sl": 95.0,
        "tp": 120.0,
        "size": 1.0,
        "atr": 1.0,
        "funding_paid": 0.0,
        "next_funding_ts": pd.Timestamp("2026-01-01 08:00:00"),
        "bars_in_trade": 1,
        "highest_pnl": 0.6,  # Above guard
    }

    bt._check_exit(
        {"open": 100.0, "high": 100.2, "low": 99.7, "close": 99.8},
        pd.Timestamp("2026-01-01 00:30:00"),
    )

    assert bt.position is not None
    assert not any(t["reason"] == "EARLY" for t in bt.trades)


def test_rsi_guard_blocks_overbought_long_signal():
    idx = pd.date_range("2026-01-01", periods=90, freq="1h")
    close = np.linspace(100.0, 140.0, len(idx))
    df = pd.DataFrame(
        {
            "open": close - 0.1,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": np.full(len(idx), 1000.0),
            "atr": np.full(len(idx), 1.0),
        },
        index=idx,
    )
    bt = OptimizedBacktest(
        slippage_model="fixed",
        slippage=0.0,
        leverage=1,
        filter_rsi_guard=True,
        filter_rsi_ob=75.0,
        sl_atr_mult=2.0,
        tp_atr_mult=2.0,
    )
    bt._external_signals = {df.index[70]: "LONG"}

    result = bt.run(df)

    assert result["error"] == "No trades"
