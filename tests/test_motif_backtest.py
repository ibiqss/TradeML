# -*- coding: utf-8 -*-

import numpy as np
import pandas as pd

from analysis.strategy_factory.motif_backtest import (
    MotifBacktestConfig,
    run_motif_backtest,
    summarize_motif_trades,
)


def _frame(rows: int = 20) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=rows, freq="1h")
    close = np.linspace(100.0, 110.0, rows)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close + 0.5,
            "atr14": np.full(rows, 1.0),
        },
        index=idx,
    )


def test_motif_backtest_enters_next_bar_and_exits_fixed_time():
    frame = _frame()
    signals = pd.Series(False, index=frame.index)
    signals.iloc[3] = True

    summary, trades = run_motif_backtest(
        frame,
        signals,
        default_side="LONG",
        config=MotifBacktestConfig(max_bars=4, fee_bps_per_side=0, slippage_bps_per_side=0),
    )

    assert summary["trades"] == 1
    assert trades.iloc[0]["signal_time"] == frame.index[3]
    assert trades.iloc[0]["entry_time"] == frame.index[4]
    assert trades.iloc[0]["exit_time"] == frame.index[7]
    assert trades.iloc[0]["holding_bars"] == 4
    assert trades.iloc[0]["exit_reason"] == "MAX_TIME"


def test_motif_backtest_declares_nonzero_entry_latency_in_trade_ledger():
    frame = _frame(rows=24)
    signals = pd.Series(False, index=frame.index)
    signals.iloc[3] = True
    _, trades = run_motif_backtest(
        frame,
        signals,
        default_side="LONG",
        config=MotifBacktestConfig(max_bars=4, entry_latency_bars=2, fee_bps_per_side=0, slippage_bps_per_side=0),
    )
    assert trades.iloc[0]["entry_time"] == frame.index[6]
    assert trades.iloc[0]["exit_time"] == frame.index[9]
    assert trades.iloc[0]["entry_latency_bars"] == 2


def test_motif_backtest_uses_side_direction_for_short():
    frame = _frame()
    signals = pd.Series(False, index=frame.index)
    signals.iloc[3] = True

    summary, trades = run_motif_backtest(
        frame,
        signals,
        default_side="SHORT",
        config=MotifBacktestConfig(max_bars=4, fee_bps_per_side=0, slippage_bps_per_side=0),
    )

    assert summary["trades"] == 1
    assert trades.iloc[0]["pnl"] < 0


def test_motif_backtest_hard_stop_is_conservative():
    frame = _frame()
    frame.iloc[4, frame.columns.get_loc("low")] = 95.0
    signals = pd.Series(False, index=frame.index)
    signals.iloc[3] = True

    _, trades = run_motif_backtest(
        frame,
        signals,
        default_side="LONG",
        config=MotifBacktestConfig(
            max_bars=8,
            stop_atr_mult=1.0,
            fee_bps_per_side=0,
            slippage_bps_per_side=0,
        ),
    )

    assert trades.iloc[0]["exit_reason"] == "SL"
    assert trades.iloc[0]["exit_time"] == frame.index[4]


def test_motif_backtest_stop_gap_fills_at_adverse_open():
    frame = _frame()
    frame.iloc[4, frame.columns.get_loc("low")] = 101.5
    frame.iloc[5, frame.columns.get_loc("open")] = 95.0
    frame.iloc[5, frame.columns.get_loc("low")] = 94.0
    signals = pd.Series(False, index=frame.index)
    signals.iloc[3] = True

    _, trades = run_motif_backtest(
        frame,
        signals,
        default_side="LONG",
        config=MotifBacktestConfig(
            max_bars=8,
            stop_atr_mult=1.0,
            fee_bps_per_side=0,
            slippage_bps_per_side=0,
        ),
    )

    assert trades.iloc[0]["exit_reason"] == "SL"
    assert trades.iloc[0]["exit_price"] == 95.0


def test_motif_backtest_does_not_overlap_positions():
    frame = _frame(rows=30)
    signals = pd.Series(False, index=frame.index)
    signals.iloc[3:10] = True
    signals.iloc[11] = True

    summary, trades = run_motif_backtest(
        frame,
        signals,
        default_side="LONG",
        config=MotifBacktestConfig(max_bars=5, fee_bps_per_side=0, slippage_bps_per_side=0),
    )

    assert summary["trades"] == 2
    assert trades.iloc[1]["entry_time"] > trades.iloc[0]["exit_time"]


def test_motif_backtest_applies_adverse_slippage_on_both_sides():
    frame = _frame()
    signals = pd.Series(False, index=frame.index)
    signals.iloc[3] = True
    config = MotifBacktestConfig(
        max_bars=1,
        fee_bps_per_side=0,
        slippage_bps_per_side=10,
    )

    _, long_trades = run_motif_backtest(
        frame,
        signals,
        default_side="LONG",
        config=config,
    )
    _, short_trades = run_motif_backtest(
        frame,
        signals,
        default_side="SHORT",
        config=config,
    )

    entry_raw = float(frame["open"].iloc[4])
    exit_raw = float(frame["close"].iloc[4])
    assert long_trades.iloc[0]["entry_price"] == entry_raw * 1.001
    assert long_trades.iloc[0]["exit_price"] == exit_raw * 0.999
    assert short_trades.iloc[0]["entry_price"] == entry_raw * 0.999
    assert short_trades.iloc[0]["exit_price"] == exit_raw * 1.001


def test_summarize_motif_trades_empty_is_stable():
    summary = summarize_motif_trades(pd.DataFrame())

    assert summary["trades"] == 0
    assert summary["total_pnl_pct"] == 0.0
    assert summary["profit_factor"] is None
