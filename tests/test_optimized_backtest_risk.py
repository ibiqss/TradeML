# -*- coding: utf-8 -*-
"""Risk regressions for optimized-backtest size constraints."""

import pandas as pd
import pytest

from analysis.optimized_backtest import OptimizedBacktest


def test_valid_size_is_unchanged_and_not_rejected():
    bt = OptimizedBacktest(
        initial_capital=100.0,
        leverage=1,
        min_notional=5.0,
        size_step=0.001,
        reject_on_min_notional=False,
    )

    assert bt._apply_size_constraints(0.1, 100.0) == pytest.approx(0.1)
    assert bt.entry_rejections == []


def test_min_notional_bump_cannot_exceed_risk_sized_amount():
    bt = OptimizedBacktest(
        initial_capital=100.0,
        leverage=10,
        risk_per_trade=0.001,
        min_notional=5.0,
        size_step=0.001,
        reject_on_min_notional=False,
    )
    risk_sized_amount = bt._calculate_position_size(100.0, 90.0)

    assert risk_sized_amount == pytest.approx(0.01)
    assert bt._apply_size_constraints(risk_sized_amount, 100.0) == 0.0
    assert bt.entry_rejections[0]["reason"] == "MIN_NOTIONAL_EXCEEDS_RISK_BUDGET"
    assert bt.entry_rejections[0]["candidate_notional"] > 5.0


def test_min_notional_bump_cannot_exceed_max_notional_cap():
    bt = OptimizedBacktest(
        initial_capital=9.0,
        leverage=1,
        risk_per_trade=0.08,
        min_notional=5.0,
        size_step=0.001,
        reject_on_min_notional=False,
    )
    risk_and_cap_sized_amount = bt._calculate_position_size(100.0, 99.0)

    assert risk_and_cap_sized_amount == pytest.approx(0.045)
    assert bt._apply_size_constraints(risk_and_cap_sized_amount, 100.0) == 0.0
    rejection = bt.entry_rejections[0]
    assert rejection["max_notional"] == pytest.approx(4.5)
    assert rejection["candidate_notional"] > rejection["max_notional"]


def test_reject_on_min_notional_is_reported_without_bumping():
    bt = OptimizedBacktest(
        initial_capital=100.0,
        min_notional=5.0,
        size_step=0.001,
        reject_on_min_notional=True,
    )

    assert bt._apply_size_constraints(0.01, 100.0) == 0.0
    assert bt.entry_rejections == [
        {
            "reason": "MIN_NOTIONAL_REJECTED",
            "entry_price": 100.0,
            "requested_size": 0.01,
            "requested_notional": 1.0,
            "rounded_size": 0.01,
            "rounded_notional": 1.0,
            "minimum_notional": 5.0,
            "max_notional": 500.0,
            "reject_on_min_notional": True,
        }
    ]


def test_no_trade_result_exposes_min_notional_rejection():
    bt = OptimizedBacktest(
        initial_capital=100.0,
        leverage=10,
        risk_per_trade=0.001,
        sl_atr_mult=10.0,
        min_notional=5.0,
        size_step=0.001,
        slippage_model="fixed",
        slippage=0.0,
        min_slippage=0.0,
        max_slippage=0.0,
        reject_on_min_notional=False,
    )

    bt._open_position("LONG", 100.0, 1.0, pd.Timestamp("2026-01-01 00:00"))
    result = bt._calculate_results()

    assert result["error"] == "No trades"
    assert result["entry_rejection_count"] == 1
    assert result["entry_rejection_reasons"] == {
        "MIN_NOTIONAL_EXCEEDS_RISK_BUDGET": 1
    }
    assert result["entry_rejections"][0]["reason"] == (
        "MIN_NOTIONAL_EXCEEDS_RISK_BUDGET"
    )

