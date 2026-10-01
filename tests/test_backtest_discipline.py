# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.backtest_discipline import (  # noqa: E402
    audit_trade_ledger,
    build_backtest_discipline_pack,
    build_report,
    monte_carlo_trade_risk,
    normalize_trade_ledger,
    run_synthetic_discipline_checks,
    walk_forward_trade_matrix,
)
from analysis.lookahead_audit import audit_signal_causality  # noqa: E402
from analysis.optimized_backtest import OptimizedBacktest  # noqa: E402


def _df(n: int = 70) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=n, freq="1h")
    return pd.DataFrame(
        {
            "open": np.full(n, 100.0),
            "high": np.full(n, 102.0),
            "low": np.full(n, 99.8),
            "close": np.full(n, 101.5),
            "volume": np.full(n, 1000.0),
            "atr": np.full(n, 1.0),
        },
        index=idx,
    )


def test_optimized_backtest_trade_pnl_includes_entry_fee():
    frame = _df()
    bt = OptimizedBacktest(
        initial_capital=100.0,
        fixed_size_mode=True,
        leverage=1,
        risk_per_trade=0.02,
        fee_rate=0.001,
        taker_fee_rate=0.001,
        slippage=0.0,
        slippage_model="fixed",
        min_slippage=0.0,
        max_slippage=0.0,
        spread_bps=0.0,
        sl_atr_mult=2.0,
        tp_atr_mult=1.0,
        max_bars=4,
        partial_close_pct=999.0,
        trail_start=999.0,
        retrace_trigger=999.0,
        stale_timeout_bars=0,
    )
    bt._external_signals = {frame.index[59]: "LONG"}

    result = bt.run(frame)
    ledger = normalize_trade_ledger(result["trades"])

    assert ledger["entry_fee"].sum() > 0
    assert ledger["exit_fee"].sum() > 0
    assert ledger["pnl"].sum() == pytest.approx(result["total_pnl"])
    assert ledger["pnl"].iloc[0] == pytest.approx(ledger["net_pnl"].iloc[0])


@pytest.mark.parametrize("side,exit_price,expected_funding_sign", [
    ("LONG", 101.0, 1.0),
    ("SHORT", 99.0, -1.0),
])
def test_funding_is_included_once_in_long_and_short_net_pnl(
    side, exit_price, expected_funding_sign
):
    entry_time = pd.Timestamp("2026-01-01 00:00")
    exit_time = entry_time + pd.Timedelta(hours=9)
    bt = OptimizedBacktest(
        initial_capital=100.0,
        fixed_size_mode=True,
        leverage=1,
        risk_per_trade=0.02,
        fee_rate=0.001,
        taker_fee_rate=0.001,
        slippage=0.0,
        slippage_model="fixed",
        min_slippage=0.0,
        max_slippage=0.0,
        spread_bps=0.0,
        sl_atr_mult=1.0,
        funding_rate_per_8h=0.001,
    )
    bt._open_position(
        side,
        100.0,
        1.0,
        entry_time,
        signal_time=entry_time - pd.Timedelta(hours=1),
        signal_bar_index=1,
        entry_bar_index=2,
    )
    position = bt.position
    bt._apply_funding_cost(entry_time + pd.Timedelta(hours=8))
    gross_pnl = bt._directional_pnl(position, exit_price)
    bt._close_position(exit_price, gross_pnl, "TEST", exit_time)

    row = bt.trades[0]
    expected_funding = (
        expected_funding_sign * position["size"] * position["entry_price"] * 0.001
    )
    expected_net = (
        gross_pnl - row["entry_fee"] - row["exit_fee"] - expected_funding
    )

    assert row["funding_paid"] == pytest.approx(expected_funding)
    assert row["net_pnl"] == pytest.approx(expected_net)
    assert row["pnl"] == pytest.approx(row["net_pnl"])
    assert bt.capital == pytest.approx(100.0 + row["net_pnl"])

    audit = audit_trade_ledger(
        bt.trades,
        {
            "total_pnl": row["net_pnl"],
            "total_trades": 1,
            "final_capital": bt.capital,
        },
        initial_capital=100.0,
    )
    assert audit["status"] == "PASS"


@pytest.mark.parametrize("side,favorable_close", [("LONG", 100.5), ("SHORT", 99.5)])
def test_partial_close_cost_allocation_and_wallet_chain_reconcile(
    side, favorable_close
):
    idx = pd.date_range("2026-01-01", periods=70, freq="1h")
    close = np.full(len(idx), 100.0)
    close[65:] = favorable_close
    frame = pd.DataFrame(
        {
            "open": np.full(len(idx), 100.0),
            "high": np.full(len(idx), 101.0),
            "low": np.full(len(idx), 99.0),
            "close": close,
            "volume": np.full(len(idx), 1000.0),
            "atr": np.full(len(idx), 1.0),
        },
        index=idx,
    )
    bt = OptimizedBacktest(
        initial_capital=100.0,
        fixed_size_mode=True,
        leverage=10,
        risk_per_trade=0.08,
        fee_rate=0.001,
        taker_fee_rate=0.001,
        slippage=0.0,
        slippage_model="fixed",
        min_slippage=0.0,
        max_slippage=0.0,
        spread_bps=0.0,
        sl_atr_mult=3.5,
        tp_atr_mult=3.0,
        max_bars=50,
        partial_close_pct=2.2,
        partial_size=0.5,
        trail_start=999.0,
        retrace_trigger=999.0,
        funding_rate_per_8h=0.001,
    )
    bt._external_signals = {idx[59]: side}

    result = bt.run(frame)
    ledger = normalize_trade_ledger(result["trades"])
    audit = audit_trade_ledger(ledger, result, initial_capital=100.0)

    assert ledger["reason"].tolist() == ["PARTIAL", "EOD"]
    assert ledger["timestamp_basis"].tolist() == [
        "candle_open_labels",
        "candle_open_labels",
    ]
    assert ledger["exit_bar_index"].notna().all()
    assert ledger["entry_fee"].sum() > 0
    assert ledger["entry_fee"].iloc[0] == pytest.approx(ledger["entry_fee"].iloc[1])
    expected_funding = (
        (1.0 if side == "LONG" else -1.0)
        * ledger["size"].sum()
        * ledger["entry_price"].iloc[0]
        * 0.001
    )
    assert ledger["funding_paid"].sum() == pytest.approx(expected_funding)
    assert ledger["pnl"].sum() == pytest.approx(result["total_pnl"])
    assert result["final_capital"] == pytest.approx(100.0 + ledger["pnl"].sum())
    assert audit["status"] == "PASS"
    assert audit["capital_reconciliation"]["method"] == "wallet_cashflow"


def test_trade_ledger_audit_reconciles_capital_and_gross_net_math():
    trades = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01 00:00"),
                "exit_time": pd.Timestamp("2026-01-01 01:00"),
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 110.0,
                "size": 2.0,
                "pnl": 16.5,
                "net_pnl": 16.5,
                "gross_pnl": 20.0,
                "entry_fee": 1.0,
                "exit_fee": 2.0,
                "funding_paid": 0.5,
                "reason": "TP",
                "capital_after": 116.5,
            },
            {
                "entry_time": pd.Timestamp("2026-01-01 02:00"),
                "exit_time": pd.Timestamp("2026-01-01 03:00"),
                "side": "SHORT",
                "entry_price": 110.0,
                "exit_price": 100.0,
                "size": 1.5,
                "pnl": 14.3,
                "net_pnl": 14.3,
                "gross_pnl": 15.0,
                "entry_fee": 0.5,
                "exit_fee": 0.4,
                "funding_paid": -0.2,
                "reason": "TP",
                "capital_after": 130.8,
            },
        ]
    )

    audit = audit_trade_ledger(
        trades,
        {"total_pnl": 30.8, "total_trades": 2},
        initial_capital=100.0,
    )

    assert audit["status"] == "PASS"
    assert audit["capital_reconciliation"]["status"] == "PASS"
    assert audit["capital_reconciliation"]["checked_rows"] == 2
    assert audit["gross_net_reconciliation"]["status"] == "PASS"
    assert audit["gross_net_reconciliation"]["checked_rows"] == 2


def test_trade_ledger_audit_fails_closed_on_capital_chain_mismatch():
    trades = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01 00:00"),
                "exit_time": pd.Timestamp("2026-01-01 01:00"),
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 101.0,
                "size": 1.0,
                "pnl": 1.0,
                "reason": "TP",
                "capital_after": 100.5,
            }
        ]
    )

    audit = audit_trade_ledger(trades, {"total_pnl": 1.0, "total_trades": 1})

    assert audit["status"] == "FAIL"
    assert "CAPITAL_AFTER_CHAIN_MISMATCH" in audit["failures"]
    assert audit["capital_reconciliation"]["status"] == "FAIL"


def test_trade_ledger_audit_fails_closed_when_breakdown_is_incomplete():
    trades = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01 00:00"),
                "exit_time": pd.Timestamp("2026-01-01 01:00"),
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 101.0,
                "size": 1.0,
                "pnl": 1.0,
                "gross_pnl": 1.0,
                "entry_fee": 0.0,
                "exit_fee": 0.0,
                "reason": "TP",
                "capital_after": 101.0,
            }
        ]
    )

    audit = audit_trade_ledger(trades, {"total_pnl": 1.0, "total_trades": 1})

    assert audit["status"] == "FAIL"
    assert "GROSS_NET_ARITHMETIC_UNVERIFIABLE" in audit["failures"]
    assert audit["gross_net_reconciliation"]["status"] == "FAIL"


def test_trade_ledger_audit_catches_same_bar_exit():
    trades = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01 00:00"),
                "exit_time": pd.Timestamp("2026-01-01 00:00"),
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 101.0,
                "size": 1.0,
                "pnl": 1.0,
                "reason": "TP",
                "capital_after": 101.0,
            }
        ]
    )

    audit = audit_trade_ledger(trades, {"total_pnl": 1.0, "total_trades": 1})

    assert audit["status"] == "FAIL"
    assert "SAME_BAR_OR_NEGATIVE_HOLD" in audit["failures"]


def test_trade_ledger_audit_catches_signal_bar_lookahead():
    trades = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01 01:00"),
                "exit_time": pd.Timestamp("2026-01-01 02:00"),
                "signal_time": pd.Timestamp("2026-01-01 00:00"),
                "signal_bar_index": 10,
                "entry_bar_index": 10,
                "side": "SHORT",
                "entry_price": 100.0,
                "exit_price": 99.0,
                "size": 1.0,
                "pnl": 1.0,
                "reason": "MAX_TIME",
                "capital_after": 101.0,
            }
        ]
    )

    audit = audit_trade_ledger(trades, {"total_pnl": 1.0, "total_trades": 1})

    assert audit["status"] == "FAIL"
    assert "SIGNAL_BAR_NOT_BEFORE_ENTRY_BAR" in audit["failures"]
    assert audit["timing_invariants"]["signal_bar_before_entry"] is False


def test_optimized_backtest_emits_ordered_signal_bar_metadata():
    frame = _df()
    bt = OptimizedBacktest(
        leverage=1,
        slippage_model="fixed",
        slippage=0.0,
        max_bars=3,
        sl_atr_mult=20.0,
        tp_atr_mult=20.0,
        partial_close_pct=999.0,
        retrace_trigger=999.0,
    )
    bt._external_signals = {frame.index[59]: "LONG"}
    result = bt.run(frame)
    audit = audit_trade_ledger(result["trades"], result)

    assert audit["status"] == "PASS"
    assert audit["timing_invariants"]["signal_bar_before_entry"] is True
    assert audit["timing_invariants"]["signal_time_before_entry"] is True


def test_signal_causality_audit_accepts_past_only_builder():
    frame = _df(12)
    cutoff = frame.index[7]

    def builder(data):
        return data["close"].rolling(3, min_periods=1).mean().gt(100.0)

    report = audit_signal_causality(frame, builder, cutoff)

    assert report["status"] == "PASS"
    assert report["changed_rows"] == []


def test_signal_causality_audit_rejects_future_close_read():
    frame = _df(12)
    cutoff = frame.index[7]

    def cheating_builder(data):
        return data["close"].shift(-1).gt(data["close"])

    report = audit_signal_causality(frame, cheating_builder, cutoff)

    assert report["status"] == "FAIL"
    assert str(cutoff) in report["changed_rows"]


def test_synthetic_backtest_discipline_report_passes_and_is_research_only():
    checks = run_synthetic_discipline_checks()
    report = build_report("SOL")

    assert checks["audit"]["status"] == "PASS"
    assert checks["discipline_pack"]["status"] == "NOT_VALIDATED"
    assert report["overall_status"] != "PASS"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False


def test_walk_forward_matrix_is_deterministic():
    trades = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01") + pd.Timedelta(hours=i),
                "exit_time": pd.Timestamp("2026-01-01") + pd.Timedelta(hours=i + 1),
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 101.0,
                "size": 1.0,
                "pnl": pnl,
                "reason": "TP" if pnl > 0 else "SL",
                "capital_after": 100.0 + pnl,
            }
            for i, pnl in enumerate([1.0, 1.0, -0.5, 1.0, -0.5, 1.0])
        ]
    )

    first = walk_forward_trade_matrix(trades, windows=3)
    second = walk_forward_trade_matrix(trades, windows=3)

    assert first == second
    assert first["evaluated_windows"] == 3
    assert first["positive_windows"] == 3
    assert first["status"] == "NOT_VALIDATED"
    assert first["diagnostic_status"] == "PASS"


def test_monte_carlo_trade_risk_is_seed_deterministic():
    trades = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01") + pd.Timedelta(hours=i),
                "exit_time": pd.Timestamp("2026-01-01") + pd.Timedelta(hours=i + 1),
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 101.0,
                "size": 1.0,
                "pnl": pnl,
                "reason": "TP" if pnl > 0 else "SL",
                "capital_after": 100.0 + pnl,
            }
            for i, pnl in enumerate([2.0, -1.0, 2.0, -1.0, 2.0, -1.0])
        ]
    )

    first = monte_carlo_trade_risk(trades, runs=50, seed=7)
    second = monte_carlo_trade_risk(trades, runs=50, seed=7)

    assert first == second
    assert first["runs"] == 50


def test_monte_carlo_trade_risk_vectorized_path_preserves_contract():
    trades = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01") + pd.Timedelta(hours=i),
                "exit_time": pd.Timestamp("2026-01-01") + pd.Timedelta(hours=i + 1),
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 101.0,
                "size": 1.0,
                "pnl": pnl,
                "reason": "TP" if pnl > 0 else "SL",
                "capital_after": 100.0 + pnl,
            }
            for i, pnl in enumerate([2.0, -1.0, 2.0, -1.0, 2.0, -1.0])
        ]
    )

    report = monte_carlo_trade_risk(trades, runs=257, seed=11)

    assert report["runs"] == 257
    assert 0.0 <= report["ruin_probability"] <= 1.0
    assert report["max_drawdown_p95"] >= report["max_drawdown_p50"]


def test_discipline_pack_fails_bad_ledger():
    trades = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01 00:00"),
                "exit_time": pd.Timestamp("2026-01-01 00:00"),
                "side": "LONG",
                "entry_price": 100.0,
                "exit_price": 99.0,
                "size": 1.0,
                "pnl": -1.0,
                "reason": "SL",
                "capital_after": 99.0,
            }
        ]
    )

    pack = build_backtest_discipline_pack(trades, {"total_pnl": -1.0, "total_trades": 1})

    assert pack["status"] == "FAIL"
    assert "LEDGER_AUDIT_FAILED" in pack["failures"]
